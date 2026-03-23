import argparse
import pickle
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
from math import pi
import time


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


# -------------------------
# Filters
# -------------------------
class LowPassFilter:
    def __init__(self, alpha=0.9):
        self.alpha = alpha
        self.initialized = False

    def apply(self, value):
        if self.initialized:
            result = self.alpha * value + (1 - self.alpha) * self.stored_value
        else:
            result = value
            self.initialized = True
        self.raw_value = value
        self.stored_value = result
        return result

    def apply_with_alpha(self, value, alpha):
        self.alpha = alpha
        return self.apply(value)

    def has_last_raw_value(self):
        return self.initialized

    def last_raw_value(self):
        return self.raw_value

    def last_value(self):
        return self.stored_value


class OneEuroFilter:
    def __init__(self, frequency=30, min_cutoff=1, beta=0, derivate_cutoff=1):
        self.frequency = frequency
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivate_cutoff = derivate_cutoff
        self.x = LowPassFilter(self.get_alpha(min_cutoff))
        self.dx = LowPassFilter(self.get_alpha(derivate_cutoff))
        self.last_timestamp = 0

    def get_alpha(self, cutoff):
        return 1.0 / (1.0 + (self.frequency / (2 * pi * cutoff)))

    def apply(self, value, value_scale, timestamp):
        if self.last_timestamp >= timestamp:
            return value
        if self.last_timestamp != 0 and timestamp != 0:
            self.frequency = 1 / (timestamp - self.last_timestamp)
        self.last_timestamp = timestamp
        if self.x.has_last_raw_value():
            dvalue = (value - self.x.last_raw_value()) * value_scale * self.frequency
        else:
            dvalue = 0
        edvalue = self.dx.apply_with_alpha(dvalue, self.get_alpha(self.derivate_cutoff))
        cutoff = self.min_cutoff + self.beta * np.abs(edvalue)
        return self.x.apply_with_alpha(value, self.get_alpha(cutoff))


class LandmarksSmoothingFilter:
    def __init__(
        self,
        frequency=30,
        min_cutoff=1,
        beta=0,
        derivate_cutoff=1,
        min_allowed_object_scale=1e-6,
        disable_value_scaling=False,
    ):
        self.frequency = frequency
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivate_cutoff = derivate_cutoff
        self.min_allowed_object_scale = min_allowed_object_scale
        self.disable_value_scaling = disable_value_scaling
        self.init = True

    @staticmethod
    def get_object_scale(landmarks):
        min_xy = np.min(landmarks[:, :2], axis=0)
        max_xy = np.max(landmarks[:, :2], axis=0)
        return np.mean(max_xy - min_xy)

    def apply(self, landmarks, timestamp=None, object_scale=0):
        if timestamp is None:
            timestamp = time.perf_counter()
        if self.init:
            self.filters = OneEuroFilter(self.frequency, self.min_cutoff, self.beta, self.derivate_cutoff)
            self.init = False

        if self.disable_value_scaling:
            value_scale = 1.0
        else:
            object_scale = object_scale if object_scale else self.get_object_scale(landmarks)
            if object_scale < self.min_allowed_object_scale:
                return landmarks
            value_scale = 1.0 / object_scale

        return self.filters.apply(landmarks, value_scale, timestamp)

    def reset(self):
        self.init = True


# -------------------------
# Viz utils
# -------------------------
def draw_hand(frame, pts, color, thickness=2):
    h, w = frame.shape[:2]
    for s, e in HAND_CONNECTIONS:
        p1 = tuple(np.round(pts[s]).astype(int))
        p2 = tuple(np.round(pts[e]).astype(int))
        if 0 <= p1[0] < w and 0 <= p1[1] < h and 0 <= p2[0] < w and 0 <= p2[1] < h:
            cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
    for p in pts:
        q = tuple(np.round(p).astype(int))
        if 0 <= q[0] < w and 0 <= q[1] < h:
            cv2.circle(frame, q, 3, color, -1, cv2.LINE_AA)


def stack_grid(frames: List[np.ndarray], cols: int) -> Optional[np.ndarray]:
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    rows = int(np.ceil(len(frames) / cols))
    grid = np.zeros((rows * h, cols * w, 3), dtype=frames[0].dtype)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = fr
    return grid


# -------------------------
# Path resolution
# -------------------------
def _resolve_path(base_dir: Path, p: str) -> Path:
    pp = Path(p).expanduser()
    if not pp.is_absolute():
        pp = (base_dir / pp).resolve()
    else:
        pp = pp.resolve()
    return pp


def _build_out_path(
    base_dir: Path,
    out_full: Optional[str],
    out_dir: Optional[str],
    out_name: Optional[str],
    default_dir: Path,
    default_name: str,
) -> Path:
    """
    优先级：
      1) out_full  (完整路径)
      2) out_dir + out_name
      3) default_dir/default_name
    """
    if out_full:
        return _resolve_path(base_dir, out_full)

    if out_dir:
        od = _resolve_path(base_dir, out_dir)
    else:
        od = default_dir

    name = out_name if out_name else default_name
    return od / name


def main():
    base_dir = Path(__file__).resolve().parent

    # 默认路径（仍然保留，但现在可被参数覆盖）
    DEFAULT_DETECTIONS = base_dir / "output" / "detections" / "bottle_2d_detections.pkl"
    DEFAULT_VIDEO_DIR = base_dir / "video" / "bottle"
    DEFAULT_OUT_DIR = base_dir / "output" / "evaluation"
    DEFAULT_OUT_NAME = "bottle_smooth_2d_vis.mp4"   # 修复原来的 bootle 拼写
    DEFAULT_FILT_DIR = base_dir / "output" / "detections"
    DEFAULT_FILT_NAME = "hand_2d_detections.pkl"    # 你原来固定写这个名字

    ap = argparse.ArgumentParser(description="Smooth and visualize 2D hand landmarks from detections pkl.")

    # ---- base ----
    ap.add_argument("--base-dir", type=str, default=str(base_dir),
                    help="项目根目录（默认=脚本所在目录）。相对路径参数都会相对它解析。")

    # ---- inputs ----
    ap.add_argument("--detections", type=str, default=str(DEFAULT_DETECTIONS),
                    help="输入 detections pkl 文件路径")
    ap.add_argument("--video-dir", type=str, default=str(DEFAULT_VIDEO_DIR),
                    help="输入视频文件夹，默认里面是 0.mp4,1.mp4,...")

    # ---- outputs: visualization video ----
    ap.add_argument("--out", type=str, default=None,
                    help="输出可视化视频完整路径（优先级最高）")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="输出可视化视频的文件夹（不提供 --out 时生效）")
    ap.add_argument("--out-name", type=str, default=None,
                    help="输出可视化视频的文件名（不提供 --out 时生效）")

    # ---- outputs: filtered detections pkl ----
    ap.add_argument("--filtered-out", type=str, default=None,
                    help="输出平滑后的 detections pkl 完整路径（优先级最高）")
    ap.add_argument("--filtered-dir", type=str, default=None,
                    help="输出平滑后的 detections pkl 文件夹（不提供 --filtered-out 时生效）")
    ap.add_argument("--filtered-name", type=str, default=None,
                    help="输出平滑后的 detections pkl 文件名（不提供 --filtered-out 时生效）")

    # ---- smoothing params ----
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--min-cutoff", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--deriv-cutoff", type=float, default=2.0)
    ap.add_argument("--no-scale", action="store_true")

    # ---- preview ----
    ap.add_argument("--preview", action="store_true", default=True)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--win-w", type=int, default=1280)
    ap.add_argument("--win-h", type=int, default=720)

    args = ap.parse_args()
    base_dir = Path(args.base_dir).expanduser().resolve()

    det_path = _resolve_path(base_dir, args.detections)
    video_dir = _resolve_path(base_dir, args.video_dir)

    out_path = _build_out_path(
        base_dir=base_dir,
        out_full=args.out,
        out_dir=args.out_dir,
        out_name=args.out_name,
        default_dir=DEFAULT_OUT_DIR,
        default_name=DEFAULT_OUT_NAME,
    )
    filt_path = _build_out_path(
        base_dir=base_dir,
        out_full=args.filtered_out,
        out_dir=args.filtered_dir,
        out_name=args.filtered_name,
        default_dir=DEFAULT_FILT_DIR,
        default_name=DEFAULT_FILT_NAME,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    filt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Input]  detections: {det_path}")
    print(f"[Input]  video_dir : {video_dir}")
    print(f"[Output] vis video : {out_path}")
    print(f"[Output] filtered  : {filt_path}")

    # ---- load detections ----
    with open(det_path, "rb") as f:
        payload = pickle.load(f)
    det_frames = payload["detections"]
    num_cams = payload.get("num_cams", len(det_frames[0]))
    print(f"Loaded detections: {len(det_frames)} frames, {num_cams} cameras")

    # ---- open videos ----
    caps: List[cv2.VideoCapture] = []
    vids_ok = True
    for cam in range(num_cams):
        path = video_dir / f"{cam}.mp4"
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            vids_ok = False
            break
        caps.append(cap)

    if vids_ok:
        fps = caps[0].get(cv2.CAP_PROP_FPS) or args.fps
        W = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        H = int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    else:
        print("[Warn] No videos found; drawing on black canvases.")
        fps, W, H = args.fps, 1280, 720

    # ---- grid layout ----
    if num_cams == 4:
        grid_cols, grid_rows = 2, 2
    else:
        grid_cols = int(np.ceil(np.sqrt(num_cams)))
        grid_rows = int(np.ceil(num_cams / grid_cols))

    # ---- filters ----
    filters = {}

    def get_filter(cam_idx, slot_idx):
        key = (cam_idx, slot_idx)
        if key not in filters:
            filters[key] = LandmarksSmoothingFilter(
                frequency=fps,
                min_cutoff=args.min_cutoff,
                beta=args.beta,
                derivate_cutoff=args.deriv_cutoff,
                disable_value_scaling=args.no_scale,
            )
        return filters[key]

    # ---- writer ----
    grid_w, grid_h = W * grid_cols, H * grid_rows
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (grid_w, grid_h))
    print(f"Writing to: {out_path}")

    smoothed_detections = []

    # ---- preview window ----
    win_name = "Smoothed 2D"
    if args.preview:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(win_name, args.win_w, args.win_h)

    # ---- loop ----
    for frame_idx, per_cam in enumerate(det_frames):
        frames = []
        smoothed_frame = []

        if vids_ok:
            valid = True
            for cap in caps:
                ok, frame = cap.read()
                if not ok:
                    valid = False
                    break
                frames.append(frame)
            if not valid:
                print(f"[Info] Video ended at frame {frame_idx}")
                break
        else:
            frames = [np.zeros((H, W, 3), dtype=np.uint8) for _ in range(num_cams)]

        timestamp = frame_idx / max(fps, 1e-6)

        for cam_idx in range(num_cams):
            dets = per_cam[cam_idx] if cam_idx < len(per_cam) else []
            smoothed_cam = []

            for slot_idx, det in enumerate(dets):
                pts = np.asarray(det[0], dtype=np.float32)
                f = get_filter(cam_idx, slot_idx)
                pts_smooth = f.apply(pts, timestamp=timestamp, object_scale=0)

                smoothed_cam.append((pts_smooth, det[1], det[2], det[3]))

                # red=raw, green=smoothed
                draw_hand(frames[cam_idx], pts, (0, 0, 255), 2)
                draw_hand(frames[cam_idx], pts_smooth, (0, 255, 0), 2)

            smoothed_frame.append(smoothed_cam)

            cv2.putText(frames[cam_idx], f"Cam {cam_idx} | Frame {frame_idx}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frames[cam_idx], "Red=raw  Green=smoothed",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        smoothed_detections.append(smoothed_frame)

        grid = stack_grid(frames, grid_cols)
        if grid is None:
            break

        writer.write(grid)

        if args.preview:
            disp = cv2.resize(grid, (args.win_w, args.win_h)) if not args.fullscreen else grid
            cv2.imshow(win_name, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                print("[Info] Early stop by user.")
                break
            if key == ord('f'):
                fs = cv2.getWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN)
                if fs == cv2.WINDOW_FULLSCREEN:
                    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(win_name, args.win_w, args.win_h)
                else:
                    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # ---- cleanup ----
    writer.release()
    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()

    # ---- save filtered detections ----
    payload["detections"] = smoothed_detections
    with open(filt_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved filtered detections to {filt_path}")
    print("Done.")


if __name__ == "__main__":
    main()
