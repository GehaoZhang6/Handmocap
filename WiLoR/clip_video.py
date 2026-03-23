#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import cv2
import os

VIDEO_EXTS_DEFAULT = [".mp4", ".avi", ".mov", ".mkv", ".m4v"]

def clip_one_video_inplace(path: Path, start: int = 0, n: int | None = None, fourcc: str = "mp4v"):
    path = Path(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    # ✅ 临时文件必须是“视频扩展名”
    tmp_path = path.with_name(path.stem + ".__tmp__" + path.suffix)

    def try_writer(codec: str):
        vw = cv2.VideoWriter(
            str(tmp_path),
            cv2.VideoWriter_fourcc(*codec),
            float(fps),
            (w, h),
        )
        return vw if vw.isOpened() else None

    # Windows 上 mp4v/avc1/H264 有时取决于你的 OpenCV 构建
    codecs_to_try = [fourcc, "mp4v", "avc1", "H264", "XVID"]
    writer = None
    for c in codecs_to_try:
        writer = try_writer(c)
        if writer is not None:
            used_codec = c
            break

    if writer is None:
        cap.release()
        raise RuntimeError(
            f"Cannot open VideoWriter for: {tmp_path}\n"
            f"Tried codecs: {codecs_to_try}\n"
            f"Tip: try output .avi with XVID, or install ffmpeg-enabled opencv."
        )

    written = 0
    while True:
        if n is not None and written >= n:
            break
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        written += 1

    writer.release()
    cap.release()

    # 原子替换
    os.replace(str(tmp_path), str(path))

    return {
        "path": str(path),
        "kept": written,
        "orig_total": total,
        "start": start,
        "fps": float(fps),
        "size": (w, h),
        "codec": used_codec,
    }


def iter_videos(video_dir: Path, recursive: bool, exts):
    it = video_dir.rglob("*") if recursive else video_dir.iterdir()
    for p in it:
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def main():
    p = argparse.ArgumentParser("Trim videos in-place: drop first <start> frames; keep rest (optionally keep only n frames).")
    p.add_argument("--video-dir", type=str, required=True, help="视频目录")
    p.add_argument("--start", type=int, default=0, help="丢弃前 start 帧（0-based），默认 0")
    p.add_argument("--n", type=int, default=None, help="可选：只保留 n 帧；不传则从 start 保留到结束（全保留）")
    p.add_argument("--fourcc", type=str, default="mp4v", help="编码：mp4v/avc1/XVID ...")
    p.add_argument("--exts", type=str, default=",".join(VIDEO_EXTS_DEFAULT), help="视频后缀，逗号分隔")
    p.add_argument("--recursive", action="store_true", help="递归子目录")
    p.add_argument("--dry-run", action="store_true", help="只打印不实际覆盖")
    args = p.parse_args()

    if args.start < 0:
        raise ValueError("--start must be >= 0")
    if args.n is not None and args.n <= 0:
        raise ValueError("--n must be > 0")

    video_dir = Path(args.video_dir).expanduser().resolve()
    if not video_dir.exists() or not video_dir.is_dir():
        raise NotADirectoryError(f"--video-dir is not a directory: {video_dir}")

    exts = {e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
            for e in args.exts.split(",") if e.strip()}

    videos = sorted(list(iter_videos(video_dir, args.recursive, exts)))
    print(f"[INFO] found {len(videos)} videos in {video_dir}")

    for i, vp in enumerate(videos, start=1):
        print(f"\n[{i}/{len(videos)}] {vp}")
        if args.dry_run:
            continue
        info = clip_one_video_inplace(vp, start=int(args.start), n=args.n, fourcc=args.fourcc)
        print(f"  -> kept={info['kept']} (orig_total={info['orig_total']}) start={info['start']} size={info['size']} fps={info['fps']:.3f}")

    print("\n✅ Done")

if __name__ == "__main__":
    main()
