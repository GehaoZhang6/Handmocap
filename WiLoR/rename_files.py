#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
from pathlib import Path

VIDEO_EXTS_DEFAULT = [".mp4", ".avi", ".mov", ".mkv", ".m4v"]

def natural_key(s: str):
    # "a2b10" -> ["a",2,"b",10]
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]

def list_videos(video_dir: Path, exts):
    videos = []
    for p in video_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            videos.append(p)
    videos.sort(key=lambda p: natural_key(p.name))
    return videos

def rename_videos_safe(videos, dry_run: bool):
    # 安全模式：如果任何目标文件名已存在则直接报错退出
    target_names = [f"{i}.mp4" for i in range(1, len(videos) + 1)]
    existing_conflicts = []
    for name in target_names:
        if (videos[0].parent / name).exists():
            existing_conflicts.append(name)
    if existing_conflicts:
        raise FileExistsError(
            f"目标文件已存在，可能覆盖：{existing_conflicts[:10]} ... "
            f"请删除/移走这些文件，或使用 --force 两阶段重命名。"
        )

    for i, src in enumerate(videos, start=1):
        dst = src.parent / f"{i}.mp4"
        print(f"{src.name}  ->  {dst.name}")
        if not dry_run:
            src.rename(dst)

def rename_videos_force(videos, dry_run: bool):
    # 两阶段重命名：先改成临时名，避免覆盖/冲突；再改成 1.mp4...
    tmp_names = []
    for idx, src in enumerate(videos, start=1):
        tmp = src.parent / f".__tmp_rename__{idx}__{src.suffix.lower()}"
        if tmp.exists():
            raise FileExistsError(f"临时文件已存在：{tmp}，请先删除。")
        tmp_names.append(tmp)

    # phase 1: src -> tmp
    for src, tmp in zip(videos, tmp_names):
        print(f"[TMP] {src.name}  ->  {tmp.name}")
        if not dry_run:
            src.rename(tmp)

    # phase 2: tmp -> final
    for i, tmp in enumerate(tmp_names, start=1):
        final = tmp.parent / f"{i}.mp4"
        print(f"[FINAL] {tmp.name}  ->  {final.name}")
        if not dry_run:
            tmp.rename(final)

def build_parser():
    p = argparse.ArgumentParser("Rename videos in a folder by filename order -> 1.mp4, 2.mp4, ...")
    p.add_argument("--video-dir", type=str, required=True, help="视频所在目录")
    p.add_argument(
        "--exts",
        type=str,
        default=",".join(VIDEO_EXTS_DEFAULT),
        help=f"允许的视频后缀，用逗号分隔。默认：{','.join(VIDEO_EXTS_DEFAULT)}",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印不执行重命名")
    p.add_argument("--force", action="store_true", help="强制两阶段重命名，避免冲突/覆盖")
    return p

def main():
    args = build_parser().parse_args()
    video_dir = Path(args.video_dir).expanduser().resolve()
    if not video_dir.exists() or not video_dir.is_dir():
        raise NotADirectoryError(f"--video-dir 不是有效目录：{video_dir}")

    exts = {e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
            for e in args.exts.split(",") if e.strip()}
    videos = list_videos(video_dir, exts)

    print(f"[INFO] video_dir = {video_dir}")
    print(f"[INFO] exts = {sorted(exts)}")
    print(f"[INFO] found {len(videos)} videos")
    if not videos:
        print("没有找到视频文件，退出。")
        return

    # 打印排序结果
    print("\n[ORDER]")
    for i, p in enumerate(videos, start=1):
        print(f"{i:03d}: {p.name}")

    print("\n[RENAME]")
    if args.force:
        rename_videos_force(videos, dry_run=args.dry_run)
    else:
        rename_videos_safe(videos, dry_run=args.dry_run)

    print("\n✅ 完成" + ("（dry-run 未实际改名）" if args.dry_run else ""))

if __name__ == "__main__":
    main()
