#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import re
import numpy as np

from dobot_control.robots.dobot_api import DobotApiDashboard, DobotApiMove

# -----------------------------
# Utils
# -----------------------------
def parse_getpose(reply: str) -> np.ndarray:
    """Parse '0,{x,y,z,rx,ry,rz},GetPose();' -> np.array([x,y,z,rx,ry,rz])"""
    if isinstance(reply, (bytes, bytearray)):
        reply = reply.decode("utf-8", errors="ignore")
    m = re.search(r"\{([^}]*)\}", reply)
    if not m:
        raise ValueError(f"No {{...}} pose block in reply: {reply}")
    nums = [float(x) for x in m.group(1).split(",")]
    if len(nums) != 6:
        raise ValueError(f"Expected 6 values, got {len(nums)}: {nums}")
    return np.array(nums, dtype=float)

def wait_key(step_name: str) -> str:
    """
    n: next (execute)
    s: skip
    q: quit
    """
    while True:
        k = input(f"\n[{step_name}] 输入 n 执行 / s 跳过 / q 退出：").strip().lower()
        if k in ("n", "s", "q"):
            return k

def print_pose(label, pose6):
    x, y, z, rx, ry, rz = pose6.tolist()
    print(f"{label}: x={x:.2f} y={y:.2f} z={z:.2f} rx={rx:.2f} ry={ry:.2f} rz={rz:.2f}")

def print_delta(label, d6, dtheta_deg=None):
    dx, dy, dz, drx, dry, drz = d6.tolist()
    msg = (f"{label}: dx={dx:.3f} dy={dy:.3f} dz={dz:.3f} "
           f"drx={drx:.3f} dry={dry:.3f} drz={drz:.3f} (mm/deg)")
    if dtheta_deg is not None:
        msg += f" | rot_angle={dtheta_deg:.3f} deg"
    print(msg)

# -----------------------------
# SO(3) helpers for rvec(deg)
# -----------------------------
def _skew(w):
    wx, wy, wz = w
    return np.array([[0, -wz, wy],
                     [wz, 0, -wx],
                     [-wy, wx, 0]], dtype=float)

def so3_exp(w):
    """w: (3,) rotation vector in radians -> R (3,3)"""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    K = _skew(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def so3_log(R):
    """R (3,3) -> w (3,) rotation vector in radians"""
    tr = np.trace(R)
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-12:
        return np.zeros(3)
    w_hat = (R - R.T) / (2.0 * np.sin(theta))
    w = np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]], dtype=float)
    return w * theta

def rvec_deg_to_R(rvec_deg):
    """rvec in degrees (axis-angle vector) -> R"""
    w = np.deg2rad(np.asarray(rvec_deg, dtype=float))
    return so3_exp(w)

def R_to_rvec_deg(R):
    """R -> rvec in degrees (axis-angle vector)"""
    w = so3_log(R)
    return np.rad2deg(w)

def rot_angle_between_rvec_deg(rvec0_deg, rvec1_deg):
    """返回两姿态的相对旋转角度（deg），比直接看 drx/dry/drz 更靠谱"""
    R0 = rvec_deg_to_R(rvec0_deg)
    R1 = rvec_deg_to_R(rvec1_deg)
    w_rel = so3_log(R0.T @ R1)  # radians
    return float(np.rad2deg(np.linalg.norm(w_rel)))

def smooth_min_jerk(u: float) -> float:
    """u in [0,1] -> s in [0,1], C2 smooth"""
    return 10*u**3 - 15*u**4 + 6*u**5

def interp_pose6_rvec_deg(p0, p1, u):
    """
    p0,p1: (6,) [x,y,z, rx,ry,rz] where rvec is in deg.
    u: [0,1] raw progress, we apply min-jerk.
    Return pose6 at progress.
    """
    s = smooth_min_jerk(u)

    t0, t1 = p0[:3], p1[:3]
    t = t0 + s * (t1 - t0)

    R0 = rvec_deg_to_R(p0[3:])
    R1 = rvec_deg_to_R(p1[3:])
    R_rel = R0.T @ R1
    w_rel = so3_log(R_rel)          # radians
    R_u = R0 @ so3_exp(s * w_rel)
    rvec_u_deg = R_to_rvec_deg(R_u)

    return np.concatenate([t, rvec_u_deg], axis=0)

def compute_num_steps(p0, p1, pos_step_mm=5.0, rot_step_deg=2.0, min_steps=2, max_steps=300):
    d = float(np.linalg.norm(p1[:3] - p0[:3]))

    R0 = rvec_deg_to_R(p0[3:])
    R1 = rvec_deg_to_R(p1[3:])
    w_rel = so3_log(R0.T @ R1)  # radians
    ang_deg = float(np.rad2deg(np.linalg.norm(w_rel)))

    n_pos = int(np.ceil(d / max(pos_step_mm, 1e-6))) + 1
    n_rot = int(np.ceil(ang_deg / max(rot_step_deg, 1e-6))) + 1
    n = max(n_pos, n_rot, min_steps)
    n = int(np.clip(n, min_steps, max_steps))
    return n, d, ang_deg

# -----------------------------
# Keyboard-controlled interpolation executor
# -----------------------------
def execute_interpolated_movl_keyboard(move, dash, p_start, p_goal,
                                       segment_name="SEG",
                                       pos_step_mm=5.0, rot_step_deg=2.0,
                                       sleep_after_cmd=0.05,
                                       show_pose_every_step=True):
    """
    每一步按键控制，并在运动前打印增量：
    - 直接增量：pose6 - p_ref  (mm/deg)
    - 旋转角增量：SO(3) 相对角度 rot_angle (deg)
    """
    N, d, ang = compute_num_steps(p_start, p_goal, pos_step_mm, rot_step_deg)
    print(f"\n[{segment_name}] dist={d:.2f} mm, rot={ang:.2f} deg -> steps N={N} "
          f"(pos_step={pos_step_mm}mm, rot_step={rot_step_deg}deg)")

    # p_ref：增量参考位姿（建议用真实当前位姿，避免累计误差）
    p_ref = parse_getpose(dash.GetPose())

    for i in range(N):
        u = 0.0 if N == 1 else i / (N - 1)
        pose6 = interp_pose6_rvec_deg(p_start, p_goal, u)

        if show_pose_every_step:
            print_pose(f"[{segment_name}] step {i+1}/{N} planned", pose6)

        # 先打印“从当前参考位姿到下一步”的增量
        d6 = pose6 - p_ref
        dtheta = rot_angle_between_rvec_deg(p_ref[3:], pose6[3:])
        print_delta(f"[{segment_name}] delta to next", d6, dtheta_deg=dtheta)

        k = wait_key(f"{segment_name} step {i+1}/{N}")
        if k == "q":
            print("Quit.")
            return False
        if k == "s":
            print("Skip this step.")
            continue

        x, y, z, rx, ry, rz = pose6.tolist()
        ret = move.MovL(x, y, z, rx, ry, rz)
        print("MovL return:", ret)

        time.sleep(sleep_after_cmd)

        p_now = parse_getpose(dash.GetPose())
        print_pose(f"[{segment_name}] pose now", p_now)

        # 更新参考位姿：下一步增量基于真实当前位置
        p_ref = p_now

    return True

# -----------------------------
# Main
# -----------------------------
def main():
    IP = "192.168.5.2"
    DASH_PORT = 29999
    MOVE_PORT = 30003

    dash = DobotApiDashboard(IP, DASH_PORT)
    move = DobotApiMove(IP, MOVE_PORT)

    dash.EnableRobot()
    dash.SpeedFactor(20)
    dash.AccJ(20)
    dash.SpeedJ(20)

    dash.SetTool(1, 0, 0, 197, 0, 0, 0)
    ret = dash.Tool(1)
    print("Tool(1) ret:", ret)

    npy_path = "./data/grasp_pose6_base_rvec_mm_deg.npy"
    target = np.load(npy_path).astype(float).reshape(6,)
    print("\nLoaded target pose6 from:", npy_path)
    print_pose("target(grasp)", target)

    p0 = parse_getpose(dash.GetPose())
    print_pose("current", p0)

    retreat_mm = 80.0
    lift_mm = 80.0

    pregrasp = target.copy()
    pregrasp[2] += retreat_mm

    lift = target.copy()
    lift[2] += lift_mm

    path = [
        ("PREGRASP", pregrasp),
        ("GRASP", target),
        ("LIFT", lift),
    ]

    POS_STEP_MM = 5.0
    ROT_STEP_DEG = 2.0
    SLEEP_AFTER = 0.05

    p_start = p0.copy()
    for seg_name, p_goal in path:
        print_pose(f"\nGoal -> {seg_name}", p_goal)

        k0 = wait_key(f"Start segment {seg_name}?")
        if k0 == "q":
            print("Quit.")
            return
        if k0 == "s":
            print(f"Skip segment {seg_name}.")
            continue

        ok = execute_interpolated_movl_keyboard(
            move, dash,
            p_start=p_start,
            p_goal=p_goal,
            segment_name=seg_name,
            pos_step_mm=POS_STEP_MM,
            rot_step_deg=ROT_STEP_DEG,
            sleep_after_cmd=SLEEP_AFTER,
            show_pose_every_step=True
        )
        if not ok:
            return

        p_start = parse_getpose(dash.GetPose())

    print("\nDone. Keyboard-controlled interpolated path finished.")

if __name__ == "__main__":
    main()
