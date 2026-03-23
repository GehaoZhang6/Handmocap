import argparse
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def draw_hand(frame_bgr: np.ndarray, pts_xy: np.ndarray, color_bgr: Tuple[int, int, int], thickness: int = 2):
    """pts_xy: (21,2)"""
    if pts_xy is None:
        return
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.shape[0] < 21:
        return

    h, w = frame_bgr.shape[:2]

    # skeleton
    for s, e in HAND_CONNECTIONS:
        p1 = pts[s]
        p2 = pts[e]
        if np.any(np.isnan(p1)) or np.any(np.isnan(p2)):
            continue
        x1, y1 = int(round(p1[0])), int(round(p1[1]))
        x2, y2 = int(round(p2[0])), int(round(p2[1]))
        if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
            cv2.line(frame_bgr, (x1, y1), (x2, y2), color_bgr, thickness, cv2.LINE_AA)

    # keypoints
    for p in pts:
        if np.any(np.isnan(p)):
            continue
        x, y = int(round(p[0])), int(round(p[1]))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(frame_bgr, (x, y), 3, color_bgr, -1, cv2.LINE_AA)


def discover_videos_in_dir(video_dir: Path, limit: Optional[int] = None) -> List[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    vids = sorted([p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if limit is not None:
        vids = vids[:limit]
    if not vids:
        raise FileNotFoundError(f"No videos found in: {video_dir}")
    return vids


def load_calibration_npz(calib_path: Path, num_cams: int):
    data = np.load(str(calib_path))
    K_list, D_list, R_list, T_list = [], [], [], []
    for i in range(num_cams):
        K_list.append(data[f"K{i}"])
        D_list.append(data[f"D{i}"])
        if i == 0:
            R_list.append(np.eye(3, dtype=np.float64))
            T_list.append(np.zeros((3, 1), dtype=np.float64))
        else:
            R_list.append(data[f"R{i}"])
            T_list.append(data[f"T{i}"].reshape(3, 1))
    return K_list, D_list, R_list, T_list


def make_collage_2x2(frames: List[np.ndarray], tile_w: int, tile_h: int) -> np.ndarray:
    """
    Always return a 2x2 collage.
    - If len(frames) > 4: only first 4 are used.
    - If len(frames) < 4: pad with black tiles.
    """
    black = np.zeros((tile_h, tile_w, 3), dtype=frames[0].dtype if frames else np.uint8)

    tiles = []
    for i in range(4):
        if i < len(frames):
            fr = frames[i]
            if fr.shape[:2] != (tile_h, tile_w):
                fr = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            tiles.append(fr)
        else:
            tiles.append(black.copy())

    top = np.hstack([tiles[0], tiles[1]])
    bottom = np.hstack([tiles[2], tiles[3]])
    return np.vstack([top, bottom])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections-2d", required=True, help="2D detections pkl (original cyan overlay)")
    ap.add_argument("--triangulated-3d", required=True, help="3D multi pkl from triangulation (list[frame][hand](21,3))")
    ap.add_argument("--calib-file", required=True, help="multi_camera_calib.npz")
    ap.add_argument("--video-dir", required=True, help="folder containing multi-view videos (sorted by filename)")
    ap.add_argument("--out", default="reproj_collage.mp4", help="output mp4 path")
    ap.add_argument("--hand-index", type=int, default=0, help="which hand to visualize per frame from 3D multi list")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--num-cams", type=int, default=None, help="limit number of cameras used (still 2x2, takes first 4)")
    ap.add_argument("--scale", type=float, default=1.0, help="resize each view (e.g., 0.5 to speed up)")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--no-preview", action="store_false", dest="preview")
    ap.set_defaults(preview=False)
    args = ap.parse_args()

    det2d_path = Path(args.detections_2d)
    tri3d_path = Path(args.triangulated_3d)
    calib_path = Path(args.calib_file)
    video_dir = Path(args.video_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- load 2d detections ----
    with open(det2d_path, "rb") as f:
        det_payload = pickle.load(f)
    det_frames = det_payload["detections"]  # list[frame][cam][det]

    # ---- load 3d multi ----
    with open(tri3d_path, "rb") as f:
        tri_frames = pickle.load(f)  # list[frame] -> list[hands] -> (21,3)

    frame_count = min(len(det_frames), len(tri_frames))
    if frame_count == 0:
        raise RuntimeError("No frames found in input pkl(s).")

    # ---- videos (take at most 4 for 2x2) ----
    video_paths_all = discover_videos_in_dir(video_dir, limit=args.num_cams)
    video_paths = video_paths_all[:4]  # <= 핵심：固定最多4路
    num_cams = len(video_paths)
    if num_cams == 0:
        raise RuntimeError("No videos available for collage.")

    # ---- calib (still load for the number of videos we actually use) ----
    K_list, D_list, R_list, T_list = load_calibration_npz(calib_path, num_cams)

    caps = []
    for p in video_paths:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {p}")
        caps.append(cap)

    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    W = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    H = int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    scale = float(args.scale)
    if scale != 1.0:
        W2, H2 = int(round(W * scale)), int(round(H * scale))
    else:
        W2, H2 = W, H

    # ---- fixed 2x2 output size ----
    out_w, out_h = 2 * W2, 2 * H2
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter: {out_path}")

    if args.preview:
        cv2.namedWindow("reproj_collage", cv2.WINDOW_NORMAL)

    # ---- fast-forward to start frame ----
    start = max(0, int(args.start_frame))
    if start > 0:
        for _ in range(start):
            for cap in caps:
                cap.grab()

    max_frames = args.max_frames if args.max_frames is not None else (frame_count - start)
    max_frames = min(max_frames, frame_count - start)

    CYAN = (255, 255, 0)   # BGR
    WHITE = (255, 255, 255)

    for fi in range(start, start + max_frames):
        # read all views
        frames = []
        ok_all = True
        for cap in caps:
            ok, fr = cap.read()
            if not ok:
                ok_all = False
                break
            if scale != 1.0:
                fr = cv2.resize(fr, (W2, H2), interpolation=cv2.INTER_AREA)
            frames.append(fr)
        if not ok_all:
            break

        # choose 3D hand
        hands3d = tri_frames[fi]
        hand3d = None
        if isinstance(hands3d, list) and len(hands3d) > args.hand_index:
            hand3d = np.asarray(hands3d[args.hand_index], dtype=np.float64)
            if hand3d.shape != (21, 3):
                hand3d = None

        # overlay per cam (only cams we use)
        for cam_idx in range(num_cams):
            fr = frames[cam_idx]

            # 2D original (cyan) - take first detection by default
            dets = det_frames[fi][cam_idx] if cam_idx < len(det_frames[fi]) else []
            if dets:
                pts2d = np.asarray(dets[0][0], dtype=np.float32)  # first hand
                if scale != 1.0:
                    pts2d = pts2d * scale
                draw_hand(fr, pts2d, CYAN, thickness=2)

            # reprojection (white)
            if hand3d is not None:
                rvec, _ = cv2.Rodrigues(R_list[cam_idx].astype(np.float64))
                tvec = T_list[cam_idx].astype(np.float64)

                proj, _ = cv2.projectPoints(hand3d, rvec, tvec, K_list[cam_idx], D_list[cam_idx])
                proj = proj.reshape(-1, 2).astype(np.float32)
                if scale != 1.0:
                    proj = proj * scale
                draw_hand(fr, proj, WHITE, thickness=2)

            # label
            cv2.putText(
                fr,
                f"Cam {cam_idx} | Frame {fi}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                fr,
                "Cyan=2D  White=Reproj(3D)",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        collage = make_collage_2x2(frames, tile_w=W2, tile_h=H2)
        writer.write(collage)

        if args.preview:
            cv2.imshow("reproj_collage", collage)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    writer.release()
    for cap in caps:
        cap.release()
    if args.preview:
        cv2.destroyAllWindows()

    print(f"[OK] Saved collage video (2x2): {out_path}")


if __name__ == "__main__":
    main()
