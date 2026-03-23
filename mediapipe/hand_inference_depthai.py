import argparse
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
import pickle

from models.depthai_hand_tracker.HandTracker import HandTracker
from video_utils import discover_sequence_videos

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Per-camera hand joint inference using HandTracker (MediaPipe backend)."
    )

    # ===== 输入路径控制 =====
    parser.add_argument(
        "--base-dir",
        default=str(Path(__file__).resolve().parent),
        help="项目根目录（默认=脚本所在目录）。如果不传 --video-dir，则会用 base-dir + sequence 走 discover_sequence_videos。",
    )
    parser.add_argument(
        "--sequence",
        default="hand",
        help="视频序列名（用于 discover_sequence_videos(base_dir, sequence)）。默认 hand。",
    )
    parser.add_argument(
        "--video-dir",
        default=None,
        help="直接指定输入视频文件夹（推荐）。传了它就不会走 discover_sequence_videos。",
    )

    # ===== 控制用多少相机/帧 =====
    parser.add_argument("--num-cams", type=int, default=None, help="最多使用前 N 个视频（相机视角数）。")
    parser.add_argument("--max-frames", type=int, default=None, help="最多处理多少帧（同步帧）。")

    # ===== 过滤阈值 =====
    parser.add_argument("--det-score-thr", type=float, default=0.5)
    parser.add_argument("--pose-score-thr", type=float, default=0.3)
    parser.add_argument("--max-hands-per-view", type=int, default=2)

    # ===== 输出路径控制 =====
    # 1) --output：完整输出路径（优先级最高）
    parser.add_argument(
        "--output",
        default=None,
        help="完整输出文件路径（.pkl）。若提供则优先使用它；相对路径会拼到 base-dir 下。",
    )
    # 2) --output-dir：输出文件夹
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出文件夹（不提供 --output 时生效）。相对路径会拼到 base-dir 下。默认=<base-dir>/output/detections",
    )
    # 3) --output-name：输出文件名
    parser.add_argument(
        "--output-name",
        default=None,
        help="输出文件名（不提供 --output 时生效）。默认=<sequence>_2d_detections.pkl",
    )

    # ===== 预览 =====
    preview_group = parser.add_mutually_exclusive_group()
    preview_group.add_argument("--preview", action="store_true", dest="preview")
    preview_group.add_argument("--no-preview", action="store_false", dest="preview")
    parser.set_defaults(preview=True)

    return parser


def draw_hand_landmarks(frame_bgr, pts, color=(0, 255, 0)):
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] < 21:
        return
    for s, e in HAND_CONNECTIONS:
        if np.any(np.isnan(pts[[s, e]])):
            continue
        p1 = (int(pts[s, 0]), int(pts[s, 1]))
        p2 = (int(pts[e, 0]), int(pts[e, 1]))
        cv2.line(frame_bgr, p1, p2, color, 2, lineType=cv2.LINE_AA)
    for x, y in pts:
        if np.isnan(x) or np.isnan(y):
            continue
        cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1, lineType=cv2.LINE_AA)


def _stack_preview_grid(frames: List[np.ndarray], columns: int = 2) -> Optional[np.ndarray]:
    if not frames:
        return None
    columns = max(1, columns)
    h, w = frames[0].shape[:2]
    grid_rows = int(np.ceil(len(frames) / columns))
    grid = np.zeros((grid_rows * h, columns * w, 3), dtype=frames[0].dtype)
    for idx, frame in enumerate(frames):
        r = idx // columns
        c = idx % columns
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = frame
    return grid


def _resolve_video_paths(
    base_dir: Path,
    sequence: str,
    num_cams: Optional[int],
    video_dir: Optional[str],
) -> List[Path]:
    """
    输入视频的来源：
      - 如果传了 --video-dir：就从该目录扫描视频文件
      - 否则：走 discover_sequence_videos(base_dir, sequence, limit=num_cams)
    """
    if video_dir:
        vdir = Path(video_dir).expanduser()
        if not vdir.is_absolute():
            vdir = base_dir / vdir
        vdir = vdir.resolve()

        exts = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
        vids = sorted([p for p in vdir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        if num_cams is not None:
            vids = vids[:num_cams]
        if len(vids) == 0:
            raise RuntimeError(f"No videos found in --video-dir: {vdir}")
        return vids

    # 默认逻辑：用你原来的 discover
    return discover_sequence_videos(base_dir, sequence, limit=num_cams)


def _build_output_path(
    base_dir: Path,
    sequence: str,
    output_full: Optional[str],
    output_dir: Optional[str],
    output_name: Optional[str],
) -> Path:
    """
    输出路径优先级：
      1) --output （完整路径）
      2) --output-dir + --output-name
      3) 默认：<base-dir>/output/detections/<sequence>_2d_detections.pkl
    """
    if output_full:
        p = Path(output_full).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return p

    # 输出文件夹
    if output_dir:
        od = Path(output_dir).expanduser()
        if not od.is_absolute():
            od = (base_dir / od).resolve()
        else:
            od = od.resolve()
    else:
        od = (base_dir / "output" / "detections").resolve()

    # 输出文件名
    if output_name:
        name = output_name
    else:
        name = f"{sequence}_2d_detections.pkl"

    return od / name


def _extract_hand_tuple(hand_obj) -> Tuple[np.ndarray, Optional[np.ndarray], str, float]:
    label = getattr(hand_obj, "label", "Unknown")
    lm = getattr(hand_obj, "landmarks", None)
    if lm is None:
        pts = np.full((21, 2), np.nan, dtype=np.float32)
    else:
        lm = np.asarray(lm)
        if lm.shape[-1] == 2:
            pts = lm.astype(np.float32)
        else:
            pts = lm[:, :2].astype(np.float32)

    score = None
    if hasattr(hand_obj, "lm_score") and hand_obj.lm_score is not None:
        try:
            score = float(hand_obj.lm_score)
        except Exception:
            pass
    if score is None and hasattr(hand_obj, "handedness") and hand_obj.handedness is not None:
        try:
            score = float(hand_obj.handedness)
        except Exception:
            pass
    if score is None:
        score = 1.0

    return pts, None, label, float(score)


def main():
    parser = build_parser()
    args = parser.parse_args()

    base_dir = Path(args.base_dir).expanduser().resolve()

    # ===== 输入视频 =====
    video_paths = _resolve_video_paths(
        base_dir=base_dir,
        sequence=args.sequence,
        num_cams=args.num_cams,
        video_dir=args.video_dir,
    )
    num_cams = len(video_paths)
    video_paths_str = [str(p) for p in video_paths]

    # ===== 输出路径 =====
    output_path = _build_output_path(
        base_dir=base_dir,
        sequence=args.sequence,
        output_full=args.output,
        output_dir=args.output_dir,
        output_name=args.output_name,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Input]  base_dir   = {base_dir}")
    if args.video_dir:
        print(f"[Input]  video_dir  = {args.video_dir}  (override)")
    print(f"[Input]  sequence   = {args.sequence}")
    print(f"[Input]  num_cams    = {num_cams}")
    for i, vp in enumerate(video_paths):
        print(f"  Cam {i}: {vp}")
    print(f"[Output] output_path = {output_path}")

    # ===== 初始化 tracker（每个相机一个）=====
    trackers: List[HandTracker] = []
    for cam_idx, path in enumerate(video_paths):
        tr = HandTracker(input_src=str(path), use_lm=True, solo=True, stats=True, trace=1)
        if hasattr(tr, "max_hands"):
            tr.max_hands = args.max_hands_per_view
        trackers.append(tr)

    # 粗略估计可同步帧数
    try:
        num_frames_est = min(
            int(tr.cap.get(cv2.CAP_PROP_FRAME_COUNT)) for tr in trackers if hasattr(tr, "cap")
        )
    except Exception:
        num_frames_est = -1

    if args.max_frames is not None:
        if num_frames_est > 0:
            num_frames_est = min(num_frames_est, args.max_frames)
        else:
            num_frames_est = args.max_frames

    if num_frames_est > 0:
        print(f"\nProcessing up to {num_frames_est} synchronized frames")
    else:
        if args.max_frames is not None:
            print(f"\nProcessing synchronized frames (limit {args.max_frames})")
        else:
            print("\nProcessing synchronized frames (unknown count)")

    detections_per_frame: List[List[List[Tuple[np.ndarray, None, str, float]]]] = []
    frame_idx = 0

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break

            frames_this_round: List[np.ndarray] = []
            detections_this_round: List[List[Tuple[np.ndarray, None, str, float]]] = []
            all_ok = True

            for cam_idx, tr in enumerate(trackers):
                frame, hands, bag = tr.next_frame()
                if frame is None:
                    all_ok = False
                    break

                dets: List[Tuple[np.ndarray, None, str, float]] = []
                for h in (hands or []):
                    pts, rect, label, score = _extract_hand_tuple(h)
                    if score < args.det_score_thr:
                        continue
                    if score < args.pose_score_thr:
                        continue
                    dets.append((pts, rect, label, score))

                if len(dets) > args.max_hands_per_view:
                    dets.sort(key=lambda x: x[3], reverse=True)
                    dets = dets[:args.max_hands_per_view]

                frames_this_round.append(frame)
                detections_this_round.append(dets)

            if not all_ok:
                break

            detections_per_frame.append(detections_this_round)

            if args.preview:
                annotated = []
                frame_label = f"Frame {frame_idx + 1}"
                for cam_idx, frame in enumerate(frames_this_round):
                    f = frame.copy()
                    for pts, _, label, score in detections_this_round[cam_idx]:
                        draw_hand_landmarks(f, pts, (0, 255, 0))
                        if pts.shape[0] >= 1 and not np.isnan(pts[0]).any():
                            p = (int(pts[0, 0]), int(pts[0, 1]))
                            cv2.putText(
                                f, f"{label} ({score:.2f})", (p[0], p[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2
                            )

                    filename = Path(video_paths[cam_idx]).name
                    cv2.putText(
                        f, f"{filename} | {frame_label}", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )
                    annotated.append(f)

                cols = 2
                grid = _stack_preview_grid(annotated, columns=cols)
                if grid is not None:
                    cv2.namedWindow("HandTracker inference", cv2.WINDOW_NORMAL)
                    cv2.imshow("HandTracker inference", grid)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        print("\n[Preview] Early stop requested by user.")
                        break

            if (frame_idx + 1) % 10 == 0:
                print(f"  Processed {frame_idx + 1} frames", end="\r")

            frame_idx += 1

    finally:
        for tr in trackers:
            try:
                tr.exit()
            except Exception:
                pass
        if args.preview:
            cv2.destroyAllWindows()

    if frame_idx == 0:
        raise RuntimeError("No frames processed; check video files and synchronization.")

    print(f"\nFinished processing {frame_idx} frames.")

    detection_payload = {
        "version": 1,
        "sequence": args.sequence,
        "video_paths": video_paths_str,
        "frame_count": frame_idx,
        "num_cams": num_cams,
        "frames_requested": args.max_frames,
        "det_config": "handtracker",
        "det_checkpoint": "mediapipe",
        "pose_config": "handtracker",
        "pose_checkpoint": "mediapipe",
        "det_score_thr": args.det_score_thr,
        "pose_score_thr": args.pose_score_thr,
        "max_hands_per_view": args.max_hands_per_view,
        "detections": detections_per_frame,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(detection_payload, f)

    print(f"Saved 2D detections to {output_path}")


if __name__ == "__main__":
    main()
