#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from pathlib import Path
import cv2


def video_to_images(video_path: Path, out_dir: Path, prefix="frame_", ext="jpg", start=0, step=1, overwrite=False):
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 控制从哪个帧开始、隔多少帧存一张
        if frame_idx >= start and ((frame_idx - start) % step == 0):
            out_path = out_dir / f"{prefix}{frame_idx:06d}.{ext}"
            if (not overwrite) and out_path.exists():
                pass
            else:
                cv2.imwrite(str(out_path), frame)
                saved += 1

        frame_idx += 1

    cap.release()
    print(f"[OK] {video_path.name}: read={frame_idx} frames, saved={saved} -> {out_dir}")


def natural_key(name: str):
    # 让 2.mp4 排在 10.mp4 前面
    import re
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def build_parser():
    p = argparse.ArgumentParser("Extract frames from multiple videos like 1.mp4,2.mp4,... into 1_frames/2_frames/...")
    p.add_argument("--video-root", type=str, required=True, help="视频目录，例如 ./video_0106_4up/hand1")
    p.add_argument("--glob", type=str, default="*.mp4", help="匹配视频文件的glob，默认 *.mp4")
    p.add_argument("--out-root", type=str, default="", help="输出根目录（默认=video-root）")
    p.add_argument("--suffix", type=str, default="_frames", help="输出文件夹后缀，默认 _frames（如 1_frames）")

    p.add_argument("--prefix", type=str, default="frame_", help="输出图片名前缀，默认 frame_")
    p.add_argument("--img-ext", type=str, default="jpg", help="输出图片后缀，默认 jpg")
    p.add_argument("--start", type=int, default=0, help="从第几帧开始保存（0-based），默认 0")
    p.add_argument("--step", type=int, default=1, help="每隔多少帧保存一张，默认 1（全保存）")
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在的图片")
    p.add_argument("--recursive", action="store_true", help="递归搜索（glob会变成 rglob）")
    return p


def main():
    args = build_parser().parse_args()

    video_root = Path(args.video_root).expanduser().resolve()
    if not video_root.exists() or not video_root.is_dir():
        raise NotADirectoryError(f"--video-root is not a directory: {video_root}")

    out_root = Path(args.out_root).expanduser().resolve() if args.out_root else video_root
    out_root.mkdir(parents=True, exist_ok=True)

    # 找视频
    if args.recursive:
        video_files = list(video_root.rglob(args.glob))
    else:
        video_files = list(video_root.glob(args.glob))

    video_files = [p for p in video_files if p.is_file()]
    video_files.sort(key=lambda p: natural_key(p.name))

    if not video_files:
        print(f"[WARN] No videos found under {video_root} with pattern {args.glob}")
        return

    print(f"[INFO] video_root={video_root}")
    print(f"[INFO] out_root={out_root}")
    print(f"[INFO] found {len(video_files)} videos")

    for video_file in video_files:
        number = video_file.stem  # 例如 "2"
        out_dir = out_root / f"{number}{args.suffix}"
        print(f"[RUN] {video_file} -> {out_dir}")
        video_to_images(
            video_file,
            out_dir,
            prefix=args.prefix,
            ext=args.img_ext,
            start=args.start,
            step=max(1, args.step),
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
