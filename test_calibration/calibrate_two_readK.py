#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import time
import numpy as np
import cv2


def make_object_points(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def find_corners(gray, pattern_size, use_sb=True):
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


def stereo_calibrate(objpoints, imgpoints1, imgpoints2, K1, dist1, K2, dist2, image_size):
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


def load_intrinsics_npz(path: str):
    """
    读取 intrinsics npz，兼容 key:
      - K + dist
      - K + D
    返回 (K, dist)
    """
    data = np.load(path, allow_pickle=False)
    if "K" not in data:
        raise KeyError(f"[intrinsics] {path} missing key 'K'")

    K = np.asarray(data["K"], dtype=np.float64)

    if "dist" in data:
        dist = np.asarray(data["dist"], dtype=np.float64)
    elif "D" in data:
        dist = np.asarray(data["D"], dtype=np.float64)
    else:
        raise KeyError(f"[intrinsics] {path} missing key 'dist' or 'D'")

    # OpenCV 接受 (N,1) / (1,N) / (N,) 都行，但统一成 (N,1) 更稳
    dist = dist.reshape(-1, 1).astype(np.float64)

    return K, dist


def main():
    parser = argparse.ArgumentParser("Pairwise camera calibration from two synced chessboard videos")

    parser.add_argument("--video1", type=str, default='./data/cal4-1/4.mp4', help="camera1 video path")
    parser.add_argument("--video2", type=str, default='./data/cal4-1/1.mp4', help="camera2 video path")

    # 关键：手动输入内参路径
    parser.add_argument("--intr1", type=str,default='./intrinsics4_merged.npz', help="cam1 intrinsics npz path (contains K and dist/D)")
    parser.add_argument("--intr2", type=str,default='./intrinsics1_merged.npz', help="cam2 intrinsics npz path (contains K and dist/D)")

    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square", type=float, default=0.023)

    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--max_pairs", type=int, default=500)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--min_pairs", type=int, default=15)

    parser.add_argument("--out_dir", type=str, default="./calib_out/4-1", help="output directory")
    parser.add_argument("--no_sb", action="store_true")
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--print_every", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 读取固定内参
    K1, dist1 = load_intrinsics_npz(args.intr1)
    K2, dist2 = load_intrinsics_npz(args.intr2)
    print(f"[INFO] Loaded intr1: {args.intr1}")
    print(f"[INFO] Loaded intr2: {args.intr2}")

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

    t0 = time.time()
    sampled_pairs = 0
    good_pairs = 0

    total_plan = int(args.max_pairs)
    if args.end >= 0:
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
            print(f"[INFO] video image_size = {image_size}")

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
            if key == 27:
                break

    print()
    cap1.release()
    cap2.release()
    if args.vis:
        cv2.destroyAllWindows()

    n = len(objpoints)
    print(f"[INFO] Collected valid pairs: {n} / sampled {sampled_pairs}")
    if n < args.min_pairs:
        raise RuntimeError(f"Not enough valid pairs ({n} < {args.min_pairs}). Try smaller stride or better videos.")

    # 只做 stereo 外参
    rms_stereo, R, T, E, F = stereo_calibrate(
        objpoints, imgpoints1, imgpoints2,
        K1, dist1, K2, dist2,
        image_size
    )
    print(f"[INFO] stereoCalibrate rms: {rms_stereo:.6f}")
    print("[INFO] R:\n", R)
    print("[INFO] T:\n", T.reshape(-1))

    extr_path = os.path.join(args.out_dir, "cam1_to_cam2_extrinsics.npz")
    save_extrinsics_npz(extr_path, R, T, E, F, rms_stereo, used_frame_indices)
    print(f"[DONE] Saved:\n  {extr_path}")


if __name__ == "__main__":
    main()


