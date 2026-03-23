#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
把四个相机的链式外参 (0-1, 1-2, 2-3) + 回环边 (3-0 / 0-3) 合并成一个 npz，
并且保存“与 multi-camera 脚本一致的格式”：

保存 keys（与 cam0 为参考一致）：
  num_cams
  K0 D0 ... K3 D3
  R1 T1 R2 T2 R3 T3          # 这里存的是 cam0 -> cam_i (x_i = R*x_0 + T)
  E1 F1 E2 F2 E3 F3          # 这里仍然存的是你输入文件里的 E/F（链边：0-1,1-2,2-3）
  E4 F4                      # 回环边文件里的 E/F（3-0 或 0-3，不改）
  loop_rot_err_deg, loop_trans_err

注意：
- 你的链边 E/F 不是 cam0->cam2 / cam0->cam3 的，因此无法“变成”那种格式；这里只是原样保存。
- R/T 则统一保存为 cam0->cam_i（和你前一个多相机脚本保持一致）。
"""

import os
import argparse
import numpy as np


# =========================
# SE(3) helpers
# =========================
def Rt_to_T(R, t):
    t = np.asarray(t).reshape(3, 1)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3:4] = t
    return T


def T_inv(T):
    R = T[:3, :3]
    t = T[:3, 3:4]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3:4] = -R.T @ t
    return Ti


def T_mul(A, B):
    return A @ B


def rot_angle_deg(R):
    tr = np.trace(R)
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    return float(theta * 180.0 / np.pi)


def transform_error(T_a, T_b):
    """compare two SE3, return rot_deg, trans_norm"""
    Delta = T_mul(T_a, T_inv(T_b))
    return rot_angle_deg(Delta[:3, :3]), float(np.linalg.norm(Delta[:3, 3]))


def Tij_from_world(Twi, Twj):
    """
    Given world->cam_i (Twi) and world->cam_j (Twj),
    return cam_i -> cam_j:
        x_j = (Twj * inv(Twi)) * x_i
    """
    return T_mul(Twj, T_inv(Twi))


# =========================
# NPZ I/O
# =========================
def load_intr(path):
    """
    intrinsics npz supports:
      - K + dist
      - K + D
    """
    z = np.load(path)
    if "K" not in z.files:
        raise KeyError(f"[intr] missing 'K' in {path}")
    K = z["K"].astype(np.float64)

    if "dist" in z.files:
        D = z["dist"].astype(np.float64)
    elif "D" in z.files:
        D = z["D"].astype(np.float64)
    else:
        raise KeyError(f"[intr] missing 'dist' or 'D' in {path}")

    # 统一成 (N,1)
    D = D.reshape(-1, 1).astype(np.float64)
    return K, D


def load_ext(path):
    """
    cam1_to_cam2_extrinsics.npz
    R,T meaning: cam1 -> cam2  (x2 = R*x1 + T)
    """
    z = np.load(path)
    if "R" not in z.files or "T" not in z.files:
        raise KeyError(f"[ext] missing 'R' or 'T' in {path}")
    R = z["R"].astype(np.float64)
    t = z["T"].astype(np.float64).reshape(3, 1)
    E = z["E"].astype(np.float64) if "E" in z.files else None
    F = z["F"].astype(np.float64) if "F" in z.files else None
    return R, t, E, F


def ext_path(pair_dir):
    return os.path.join(pair_dir, "cam1_to_cam2_extrinsics.npz")


# =========================
# Build world poses from chain edges
# Cameras: 0-1-2-3
# =========================
def chain_to_world(T01, T12, T23, base=0):
    """
    T01: 0->1, T12: 1->2, T23: 2->3
    Returns Twc[i] = world(base)->cam_i (4x4)
    """
    Twc = [None] * 4
    Twc[base] = np.eye(4, dtype=np.float64)

    if base == 0:
        Twc[1] = T_mul(T01, Twc[0])
        Twc[2] = T_mul(T12, Twc[1])
        Twc[3] = T_mul(T23, Twc[2])
    elif base == 1:
        Twc[0] = T_mul(T_inv(T01), Twc[1])
        Twc[2] = T_mul(T12, Twc[1])
        Twc[3] = T_mul(T23, Twc[2])
    elif base == 2:
        Twc[1] = T_mul(T_inv(T12), Twc[2])
        Twc[0] = T_mul(T_inv(T01), Twc[1])
        Twc[3] = T_mul(T23, Twc[2])
    elif base == 3:
        Twc[2] = T_mul(T_inv(T23), Twc[3])
        Twc[1] = T_mul(T_inv(T12), Twc[2])
        Twc[0] = T_mul(T_inv(T01), Twc[1])
    else:
        raise ValueError("base must be 0..3")

    for i in range(4):
        if Twc[i] is None:
            raise RuntimeError("Failed to compute world poses.")
    return Twc


# =========================
# Save merged (cam0-ref format)
# =========================
def save_merged_cam0_ref(out_path, Ks, Ds, Twc, Es_chain, Fs_chain, loop_info):
    """
    保存为 cam0 参考格式（对齐 multi-camera 脚本的 key/含义）：

    - num_cams
    - K0..K3, D0..D3
    - R1/T1, R2/T2, R3/T3 : cam0->cam_i (x_i = R*x0 + T)
    - E1/F1, E2/F2, E3/F3 : 仍然是链边文件里的 E/F（0-1,1-2,2-3），原样存
    - E4/F4                : 回环边文件里的 E/F，原样存
    - loop_rot_err_deg, loop_trans_err
    """
    data = {"num_cams": np.int32(4)}

    for i in range(4):
        data[f"K{i}"] = Ks[i].astype(np.float64)
        data[f"D{i}"] = Ds[i].astype(np.float64)

    # cam0->cam_i
    for i in range(1, 4):
        T0i = Tij_from_world(Twc[0], Twc[i])
        data[f"R{i}"] = T0i[:3, :3].astype(np.float64)
        data[f"T{i}"] = T0i[:3, 3:4].astype(np.float64)

    # 链边 E/F：E1,F1=0-1; E2,F2=1-2; E3,F3=2-3
    for k in range(1, 4):
        E = Es_chain[k - 1]
        F = Fs_chain[k - 1]
        if E is not None:
            data[f"E{k}"] = E.astype(np.float64)
        if F is not None:
            data[f"F{k}"] = F.astype(np.float64)

    # 回环边
    if loop_info.get("E4", None) is not None:
        data["E4"] = loop_info["E4"].astype(np.float64)
    if loop_info.get("F4", None) is not None:
        data["F4"] = loop_info["F4"].astype(np.float64)

    data["loop_rot_err_deg"] = np.float64(loop_info["loop_rot_err_deg"])
    data["loop_trans_err"] = np.float64(loop_info["loop_trans_err"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, **data)


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser(
        "Merge chain calibrations (1-2,2-3,3-4) + loop edge (4-1) into one npz (cam0-ref format)"
    )
    parser.add_argument("--dir12", type=str, default="./calib_out/1-2", help="folder for 1-2 extr (0->1)")
    parser.add_argument("--dir23", type=str, default="./calib_out/2-3", help="folder for 2-3 extr (1->2)")
    parser.add_argument("--dir34", type=str, default="./calib_out/3-4", help="folder for 3-4 extr (2->3)")
    parser.add_argument("--dir41", type=str, default="./calib_out/4-1", help="folder for 4-1 extr (3->0 or 0->3)")

    # 关键：指定四个相机内参
    parser.add_argument("--intr0", type=str, default="./intrinsics1_merged.npz", help="cam0 intrinsics npz path (K+dist/D)")
    parser.add_argument("--intr1", type=str, default="./intrinsics2_merged.npz", help="cam1 intrinsics npz path (K+dist/D)")
    parser.add_argument("--intr2", type=str, default="./intrinsics3_merged.npz", help="cam2 intrinsics npz path (K+dist/D)")
    parser.add_argument("--intr3", type=str, default="./intrinsics4_merged.npz", help="cam3 intrinsics npz path (K+dist/D)")

    parser.add_argument("--base", type=int, default=0, help="base camera index as world origin (only for chain solving; save is always cam0-ref)")
    parser.add_argument("--out", type=str, default="./calib_out/merged_4cams_loop.npz", help="output merged npz path")
    args = parser.parse_args()

    # ---- load intrinsics ----
    Ks = [None] * 4
    Ds = [None] * 4
    Ks[0], Ds[0] = load_intr(args.intr0)
    Ks[1], Ds[1] = load_intr(args.intr1)
    Ks[2], Ds[2] = load_intr(args.intr2)
    Ks[3], Ds[3] = load_intr(args.intr3)

    print("====== Using user-specified intrinsics ======")
    for i, p in enumerate([args.intr0, args.intr1, args.intr2, args.intr3]):
        K = Ks[i]
        D = Ds[i]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        print(f"[cam{i}] {p}")
        print(f"       fx={fx:.3f}, fy={fy:.3f}, cx={cx:.3f}, cy={cy:.3f}, dist_len={D.shape[0]}")
    print("===========================================\n")

    # ---- load extrinsics ----
    R01, t01, E1, F1 = load_ext(ext_path(args.dir12))
    T01 = Rt_to_T(R01, t01)  # 0->1

    R12, t12, E2, F2 = load_ext(ext_path(args.dir23))
    T12 = Rt_to_T(R12, t12)  # 1->2

    R23, t23, E3, F3 = load_ext(ext_path(args.dir34))
    T23 = Rt_to_T(R23, t23)  # 2->3

    # loop edge: from dir41
    Rloop, tloop, E4, F4 = load_ext(ext_path(args.dir41))
    Tloop_file = Rt_to_T(Rloop, tloop)  # either 3->0 OR 0->3

    # ---- compute world poses from chain ----
    Twc = chain_to_world(T01, T12, T23, base=args.base)

    # chain gives 0->3 (基于 Twc)
    T03_chain = Tij_from_world(Twc[0], Twc[3])

    # case A: file is 3->0, so invert to get 0->3
    T03_A = T_inv(Tloop_file)
    # case B: file is already 0->3
    T03_B = Tloop_file

    errA = transform_error(T03_chain, T03_A)
    errB = transform_error(T03_chain, T03_B)

    print("[LOOP-CHECK] compare chain 0->3 with BOTH interpretations of 4-1 extr:")
    print(f"  A (inv(file)): rot={errA[0]:.6f} deg, trans={errA[1]:.6f}")
    print(f"  B (file):      rot={errB[0]:.6f} deg, trans={errB[1]:.6f}")

    # 简单的“rot+trans”打分选择更小的那种解释
    use_invert = not (errB[0] + errB[1] < errA[0] + errA[1])
    if use_invert:
        print("[LOOP-CHECK] ==> Your dir41 extr is likely 3->0 (you SHOULD invert).")
        T03_direct = T_inv(Tloop_file)
    else:
        print("[LOOP-CHECK] ==> Your dir41 extr is likely 0->3 already (you should NOT invert).")
        T03_direct = Tloop_file

    # ---- edge diagnostics ----
    print("\n====== Edge error diagnostics (pred from chain world poses vs measured) ======")
    T01_pred = Tij_from_world(Twc[0], Twc[1])
    eR, eT = transform_error(T01_pred, T01)
    print(f"[edge 0->1] rot_err={eR:.4f} deg, trans_err={eT:.6f}")

    T12_pred = Tij_from_world(Twc[1], Twc[2])
    eR, eT = transform_error(T12_pred, T12)
    print(f"[edge 1->2] rot_err={eR:.4f} deg, trans_err={eT:.6f}")

    T23_pred = Tij_from_world(Twc[2], Twc[3])
    eR, eT = transform_error(T23_pred, T23)
    print(f"[edge 2->3] rot_err={eR:.4f} deg, trans_err={eT:.6f}")
    print("==========================================================================\n")

    # ---- final loop error ----
    loop_rot, loop_trans = transform_error(T03_chain, T03_direct)
    print("[LOOP] Compare cam0->cam3 chain (0->1->2->3) vs direct (from dir41, with auto invert decision):")
    print(f"       rot_err_deg = {loop_rot:.6f} deg")
    print(f"       trans_err   = {loop_trans:.6f} (same unit as T)\n")

    # ---- save merged ----
    Es_chain = [E1, E2, E3]
    Fs_chain = [F1, F2, F3]
    loop_info = {
        "E4": E4,
        "F4": F4,
        "loop_rot_err_deg": loop_rot,
        "loop_trans_err": loop_trans,
    }

    save_merged_cam0_ref(args.out, Ks, Ds, Twc, Es_chain, Fs_chain, loop_info)
    z = np.load(args.out)

    print(f"[DONE] merged saved to: {args.out}")
    print("[DONE] keys:", z.files)

    # 额外：把 R/T 的含义再打印一次（cam0->cami）
    print("\n====== Saved extrinsics meaning (cam0 -> cam_i) ======")
    for i in range(1, 4):
        R = z[f"R{i}"]
        T = z[f"T{i}"].reshape(3)
        print(f"[cam0->cam{i}] T = ({T[0]:.6f}, {T[1]:.6f}, {T[2]:.6f})")

    print("=====================================================")


if __name__ == "__main__":
    main()
