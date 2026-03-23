import re
from pathlib import Path
from typing import List, Optional

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi")


def _video_sort_key(path: Path):
    """Sort helper that prioritizes trailing integers in file stems."""
    match = re.search(r"(\d+)", path.stem)
    index = int(match.group(1)) if match else float("inf")
    return (index, path.stem.lower(), path.name.lower())


def discover_videos_in_dir(
    directory: Path,
    limit: Optional[int] = None,
    require_files: bool = True,
) -> List[Path]:
    """Return sorted video files inside a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Video directory not found: {directory}")

    candidates = sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ],
        key=_video_sort_key,
    )

    if not candidates and require_files:
        raise FileNotFoundError(
            f"No video files with extensions {VIDEO_EXTENSIONS} found in {directory}"
        )

    if limit is not None:
        if len(candidates) < limit:
            raise RuntimeError(
                f"Requested {limit} video(s) but only found {len(candidates)} in {directory}"
            )
        candidates = candidates[:limit]

    return candidates


def discover_sequence_videos(
    base_dir: Path,
    sequence: str,
    limit: Optional[int] = None,
    require_files: bool = True,
) -> List[Path]:
    """Find sequentially named videos under video/<sequence>/."""
    video_dir = base_dir / "video" / sequence
    return discover_videos_in_dir(video_dir, limit=limit, require_files=require_files)
