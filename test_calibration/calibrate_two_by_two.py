#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import time
import numpy as np
import cv2


def make_object_points(pattern_size, square_size):
    """
    pattern_size: (cols, rows)  例如 9x6 内角点
    square_size:  单位(米/毫米均可，但要一致)，例如 0.025 表示 25mm
    """
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def find_corners(gray, pattern_size, use_sb=True):
    """
    返回: ok, corners(N,1,2)
    """
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(
            gray,
            pattern_size,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if ok:
            corners = corners.reshape(-1, 1, 2).astype(np.float32)
            return True, corners
        return False, None
    else:
        ok, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not ok:
            return False, None
        corners = corners.astype(np.float32)
        return True, corners


def refine_corners(gray, corners):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)
    cv2.cornerSubPix(
        gray,
        corners,
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=criteria
    )
    return corners


def iter_synced_frames(cap1, cap2, stride=10, max_pairs=500, start_frame=0, end_frame=-1):
    """
    逐对读取同步帧（已按 stride 抽样）。默认每 stride 取一对。
    """
    if start_frame > 0:
        cap1.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    idx = start_frame
    used = 0
    while True:
        if end_frame >= 0 and idx > end_frame:
            break

        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        if not ret1 or not ret2:
            break

        if (idx - start_frame) % stride == 0:
            yield idx, frame1, frame2
            used += 1
            if used >= max_pairs:
                break

        idx += 1


def calibrate_single_camera(objpoints, imgpoints, image_size):
    """
    返回: rms, K, dist, rvecs, tvecs
    """
    flags = 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None,
        flags=flags
    )
    return rms, K, dist, rvecs, tvecs


def stereo_calibrate(objpoints, imgpoints1, imgpoints2, K1, dist1, K2, dist2, image_size):
    """
    在固定内参下估计外参 (R,T)。
    """
    flags = cv2.CALIB_FIX_INTRINSIC
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    rms, K1_out, dist1_out, K2_out, dist2_out, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints1,
        imgpoints2,
        K1,
        dist1,
        K2,
        dist2,
        image_size,
        criteria=criteria,
        flags=flags
    )
    return rms, R, T, E, F

def save_intrinsics_npz(out_path, K, dist, rms, image_size, used_frame_indices):
    np.savez(
        out_path,
        K=K.astype(np.float64),
        dist=dist.astype(np.float64),
        rms=float(rms),
        image_size=np.array(image_size, dtype=np.int32),
        used_frame_indices=np.array(used_frame_indices, dtype=np.int32),
    )

def save_extrinsics_npz(out_path, R, T, E, F, rms, used_frame_indices):
    np.savez(
        out_path,
        R=R.astype(np.float64),
        T=T.astype(np.float64),
        E=E.astype(np.float64),
        F=F.astype(np.float64),
        rms=float(rms),
        used_frame_indices=np.array(used_frame_indices, dtype=np.int32),
    )

def _format_bar(x, width=28):
    x = max(0.0, min(1.0, float(x)))
    n = int(round(x * width))
    return "[" + "#" * n + "." * (width - n) + "]"

def main():
    parser = argparse.ArgumentParser("Pairwise camera calibration from two synced chessboard videos")
    parser.add_argument("--video1", type=str, default='./data/cal4-1/4.mp4', help="camera1 video path")
    parser.add_argument("--video2", type=str, default='./data/cal4-1/1.mp4', help="camera2 video path")
    parser.add_argument("--cols", type=int, default=9, help="chessboard inner corners columns (e.g., 9)")
    parser.add_argument("--rows", type=int, default=6, help="chessboard inner corners rows (e.g., 6)")
    parser.add_argument("--square", type=float, default=0.023, help="square size (e.g., 0.025 for 25mm)")
    parser.add_argument("--stride", type=int, default=20, help="sample every N frames (default: 10)")
    parser.add_argument("--max_pairs", type=int, default=500, help="max used frame pairs (default: 500)")
    parser.add_argument("--start", type=int, default=0, help="start frame index (default: 0)")
    parser.add_argument("--end", type=int, default=-1, help="end frame index, -1 means to end")
    parser.add_argument("--min_pairs", type=int, default=15, help="minimum valid pairs required (default: 15)")
    parser.add_argument("--out_dir", type=str, default="./calib_out/4-1", help="output directory")
    parser.add_argument("--no_sb", action="store_true", help="disable findChessboardCornersSB")
    parser.add_argument("--vis", action="store_true", help="visualize detected corners (debug)")
    # 进度打印控制
    parser.add_argument("--print_every", type=int, default=10, help="print progress every N sampled pairs (default: 10)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pattern_size = (args.cols, args.rows)
    objp = make_object_points(pattern_size, args.square)

    cap1 = cv2.VideoCapture(args.video1)
    cap2 = cv2.VideoCapture(args.video2)
    if not cap1.isOpened():
        raise RuntimeError(f"Could not open video1: {args.video1}")
    if not cap2.isOpened():
        raise RuntimeError(f"Could not open video2: {args.video2}")

    objpoints = []
    imgpoints1 = []
    imgpoints2 = []
    used_frame_indices = []

    image_size = None
    use_sb = (not args.no_sb)

    # 进度统计
    t0 = time.time()
    sampled_pairs = 0
    good_pairs = 0

    # 预估本次最多会处理多少对（用于进度条显示）
    total_plan = int(args.max_pairs)
    if args.end >= 0:
        # end/start 是原始帧编号；iter_synced_frames 内部按 stride 抽样
        possible = (max(0, args.end - args.start) // max(1, args.stride)) + 1
        total_plan = min(total_plan, possible)

    for idx, frame1, frame2 in iter_synced_frames(
        cap1, cap2,
        stride=args.stride,
        max_pairs=args.max_pairs,
        start_frame=args.start,
        end_frame=args.end
    ):
        sampled_pairs += 1

        if image_size is None:
            h1, w1 = frame1.shape[:2]
            h2, w2 = frame2.shape[:2]
            if (w1, h1) != (w2, h2):
                raise ValueError(
                    f"Video resolutions differ: cam1={(w1,h1)} cam2={(w2,h2)}. "
                    "Please resize beforehand or modify code to handle separately."
                )
            image_size = (w1, h1)

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        ok1, corners1 = find_corners(gray1, pattern_size, use_sb=use_sb)
        ok2, corners2 = find_corners(gray2, pattern_size, use_sb=use_sb)

        if ok1 and ok2:
            corners1 = refine_corners(gray1, corners1)
            corners2 = refine_corners(gray2, corners2)

            objpoints.append(objp.copy())
            imgpoints1.append(corners1)
            imgpoints2.append(corners2)
            used_frame_indices.append(idx)
            good_pairs += 1

        # ===== 进度打印 =====
        if (sampled_pairs % args.print_every == 0) or (sampled_pairs == total_plan):
            elapsed = time.time() - t0
            fps = sampled_pairs / max(1e-6, elapsed)
            success_rate = (good_pairs / max(1, sampled_pairs)) * 100.0
            prog = sampled_pairs / max(1, total_plan)

            msg = (
                f"\r{_format_bar(prog)} "
                f"{sampled_pairs:4d}/{total_plan:4d} pairs | "
                f"frame={idx:6d} | "
                f"good={good_pairs:4d} ({success_rate:5.1f}%) | "
                f"{fps:5.1f} pairs/s"
            )
            print(msg, end="", flush=True)

        if args.vis and ok1 and ok2:
            vis1 = frame1.copy()
            vis2 = frame2.copy()
            cv2.drawChessboardCorners(vis1, pattern_size, corners1, True)
            cv2.drawChessboardCorners(vis2, pattern_size, corners2, True)
            both = np.concatenate([vis1, vis2], axis=1)
            cv2.imshow("corners (cam1 | cam2)", both)
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

    print()  # 换行，避免进度条卡在一行
    cap1.release()
    cap2.release()
    if args.vis:
        cv2.destroyAllWindows()

    n = len(objpoints)
    print(f"[INFO] Collected valid pairs: {n} / sampled {sampled_pairs}")
    if n < args.min_pairs:
        raise RuntimeError(f"Not enough valid pairs ({n} < {args.min_pairs}). Try smaller stride or better videos.")

    # 1) 单目标定（内参）
    rms1, K1, dist1, rvecs1, tvecs1 = calibrate_single_camera(objpoints, imgpoints1, image_size)
    rms2, K2, dist2, rvecs2, tvecs2 = calibrate_single_camera(objpoints, imgpoints2, image_size)
    print(f"[INFO] cam1 calibrate rms: {rms1:.6f}")
    print(f"[INFO] cam2 calibrate rms: {rms2:.6f}")

    # 2) 双目标定（外参）
    rms_stereo, R, T, E, F = stereo_calibrate(
        objpoints, imgpoints1, imgpoints2,
        K1, dist1, K2, dist2,
        image_size
    )
    print(f"[INFO] stereoCalibrate rms: {rms_stereo:.6f}")
    print("[INFO] R:\n", R)
    print("[INFO] T:\n", T.reshape(-1))

    # 3) 保存 npz
    cam1_path = os.path.join(args.out_dir, "cam1_intrinsics.npz")
    cam2_path = os.path.join(args.out_dir, "cam2_intrinsics.npz")
    extr_path = os.path.join(args.out_dir, "cam1_to_cam2_extrinsics.npz")

    save_intrinsics_npz(cam1_path, K1, dist1, rms1, image_size, used_frame_indices)
    save_intrinsics_npz(cam2_path, K2, dist2, rms2, image_size, used_frame_indices)
    save_extrinsics_npz(extr_path, R, T, E, F, rms_stereo, used_frame_indices)

    print(f"[DONE] Saved:\n  {cam1_path}\n  {cam2_path}\n  {extr_path}")


if __name__ == "__main__":
    main()
