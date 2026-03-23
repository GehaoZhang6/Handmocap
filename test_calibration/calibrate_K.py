#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import time
import numpy as np
import cv2


def make_object_points(cols, rows, square_size):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def detect_corners(gray, pattern_size):
    # Prefer SB if available (more robust)
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(
            gray, pattern_size,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if ok:
            return True, corners.reshape(-1, 1, 2).astype(np.float32)
        return False, None

    ok, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ok:
        return False, None
    return True, corners.astype(np.float32)


def refine(gray, corners):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)
    cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners


def _format_bar(x, width=28):
    x = max(0.0, min(1.0, float(x)))
    n = int(round(x * width))
    return "[" + "#" * n + "." * (width - n) + "]"


def collect_points_from_video(
    video_path,
    pattern_size,
    objp,
    stride=5,
    max_frames=500,
    start=0,
    end=-1,
    print_every=20,
    label="A",
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    # Plan total sampled steps for progress (best effort)
    total_plan = max_frames
    if end >= 0:
        possible = (max(0, end - start) // max(1, stride)) + 1
        total_plan = min(total_plan, possible)

    objpoints, imgpoints, used_idx = [], [], []
    image_size = None

    sampled = 0        # sampled pairs (every stride)
    good = 0           # detected corners
    t0 = time.time()

    idx = start
    while True:
        if end >= 0 and idx > end:
            break

        ret, frame = cap.read()
        if not ret:
            break

        if (idx - start) % stride != 0:
            idx += 1
            continue

        sampled += 1

        if image_size is None:
            h, w = frame.shape[:2]
            image_size = (w, h)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, corners = detect_corners(gray, pattern_size)
        if ok:
            corners = refine(gray, corners)
            objpoints.append(objp.copy())
            imgpoints.append(corners)
            used_idx.append(idx)
            good += 1
            if good >= max_frames:
                # reached the requested number of valid frames
                break

        # progress print
        if (sampled % print_every == 0) or (sampled == total_plan):
            elapsed = time.time() - t0
            speed = sampled / max(1e-6, elapsed)
            prog = sampled / max(1, total_plan)
            succ = 100.0 * good / max(1, sampled)
            msg = (
                f"\r{label} {_format_bar(prog)} "
                f"{sampled:4d}/{total_plan:4d} sampled | "
                f"frame={idx:7d} | "
                f"good={good:4d} ({succ:5.1f}%) | "
                f"{speed:5.1f} samp/s"
            )
            print(msg, end="", flush=True)

        idx += 1

    print()  # newline after progress line
    cap.release()
    return objpoints, imgpoints, used_idx, image_size

def main():
    parser = argparse.ArgumentParser("Calibrate ONE camera intrinsics from TWO videos (merge observations)")
    parser.add_argument("--video_a", type=str, default='./data/cal3-4/4.mp4', help="video path A (same camera)")
    parser.add_argument("--video_b", type=str, default='./data/cal4-1/4.mp4', help="video path B (same camera)")
    parser.add_argument("--cols", type=int, default=9, help="inner corners cols (e.g., 9)")
    parser.add_argument("--rows", type=int, default=6, help="inner corners rows (e.g., 6)")
    parser.add_argument("--square", type=float, default=0.023, help="square size (m/mm, consistent)")
    parser.add_argument("--stride", type=int, default=20, help="sample every N frames")
    parser.add_argument("--max_frames", type=int, default=500, help="max valid frames per video")
    parser.add_argument("--start", type=int, default=0, help="start frame index")
    parser.add_argument("--end", type=int, default=-1, help="end frame index (-1 to end)")
    parser.add_argument("--min_frames", type=int, default=20, help="min valid frames total")
    parser.add_argument("--print_every", type=int, default=20, help="print progress every N sampled frames")
    parser.add_argument("--out", type=str, default="./intrinsics4_merged.npz", help="output npz path")
    args = parser.parse_args()

    pattern_size = (args.cols, args.rows)
    objp = make_object_points(args.cols, args.rows, args.square)

    obj_a, img_a, idx_a, size_a = collect_points_from_video(
        args.video_a, pattern_size, objp,
        stride=args.stride, max_frames=args.max_frames,
        start=args.start, end=args.end,
        print_every=args.print_every, label="A"
    )
    obj_b, img_b, idx_b, size_b = collect_points_from_video(
        args.video_b, pattern_size, objp,
        stride=args.stride, max_frames=args.max_frames,
        start=args.start, end=args.end,
        print_every=args.print_every, label="B"
    )

    if size_a is None and size_b is None:
        raise RuntimeError("No frames read from both videos.")
    if size_a is None:
        image_size = size_b
    elif size_b is None:
        image_size = size_a
    else:
        if size_a != size_b:
            raise ValueError(f"Video resolutions differ: A={size_a}, B={size_b}. Please resize to match.")
        image_size = size_a

    objpoints = obj_a + obj_b
    imgpoints = img_a + img_b

    n = len(objpoints)
    print(f"[INFO] valid frames: videoA={len(obj_a)}, videoB={len(obj_b)}, total={n}")
    if n < args.min_frames:
        raise RuntimeError(f"Not enough valid frames total ({n} < {args.min_frames}).")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )
    print(f"[INFO] rms reprojection error: {rms:.6f}")
    print("[INFO] K:\n", K)
    print("[INFO] dist:\n", dist.reshape(-1))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        K=K.astype(np.float64),
        dist=dist.astype(np.float64),
        rms=float(rms),
        image_size=np.array(image_size, dtype=np.int32),
        used_frame_indices_a=np.array(idx_a, dtype=np.int32),
        used_frame_indices_b=np.array(idx_b, dtype=np.int32),
    )
    print(f"[DONE] saved to: {args.out}")


if __name__ == "__main__":
    main()
