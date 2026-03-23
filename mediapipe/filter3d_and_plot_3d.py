#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
3D Hand Tracking Evaluation & Visualization (CLI controlled)
- Supports input: .npy / .npz / .pkl
- Supports multi-hand pkl: list[frame] -> list[hands] -> ndarray(21,3)

Extra:
- --camera-view: transform points from cam0 coords to --view-cam coords using calibration npz (R{i},T{i})
- Then map OpenCV camera coords (x right, y down, z forward) to Matplotlib coords (x, z, -y)
- And set view_init to a camera-like view (can override with --elev/--azim)
"""

import argparse
import pickle
from pathlib import Path
from typing import Optional, Dict, Any, Union, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import cv2


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


# =========================
# Multi-hand selection utils
# =========================
def _valid_count_21x3(arr: np.ndarray) -> int:
    arr = np.asarray(arr)
    if arr.shape != (21, 3):
        return 0
    return int((~np.isnan(arr).any(axis=1)).sum())


def _select_one_hand_from_frame(frame_obj, hand_id: int = -1) -> np.ndarray:
    """
    frame_obj:
      - ndarray(21,3) OR
      - list[hands] where each hand is ndarray(21,3)
    returns ndarray(21,3) or all-nan if none
    """
    nan21 = np.full((21, 3), np.nan, dtype=np.float32)

    if isinstance(frame_obj, np.ndarray):
        return frame_obj.astype(np.float32) if frame_obj.shape == (21, 3) else nan21

    if isinstance(frame_obj, list):
        if len(frame_obj) == 0:
            return nan21

        # fixed hand index
        if hand_id is not None and hand_id >= 0:
            if hand_id < len(frame_obj):
                cand = np.asarray(frame_obj[hand_id])
                return cand.astype(np.float32) if cand.shape == (21, 3) else nan21
            return nan21

        # auto: choose most valid points
        best = None
        best_score = -1
        for h in frame_obj:
            cand = np.asarray(h)
            score = _valid_count_21x3(cand)
            if score > best_score:
                best_score = score
                best = cand

        if best is None or best_score <= 0:
            return nan21
        return best.astype(np.float32)

    return nan21


# =========================
# IO: load any tracking file
# =========================
def load_hand_data(tracking_file: Union[str, Path], hand_id: int = -1) -> np.ndarray:
    """
    Returns:
      - (T,21,3) float32, with NaNs for missing
    """
    tracking_file = Path(tracking_file)
    if not tracking_file.exists():
        raise FileNotFoundError(f"Tracking file not found: {tracking_file}")

    suf = tracking_file.suffix.lower()

    if suf == ".npy":
        data = np.load(str(tracking_file))
        data = np.asarray(data, dtype=np.float32)
        print(f"[IO] Loaded npy: path={tracking_file}, shape={data.shape}")
        return data

    if suf == ".npz":
        z = np.load(str(tracking_file), allow_pickle=True)
        for key in ["hand_data", "hand_3d_positions", "data", "arr_0"]:
            if key in z:
                data = np.asarray(z[key], dtype=np.float32)
                print(f"[IO] Loaded npz[{key}]: path={tracking_file}, shape={data.shape}")
                return data
        first_key = list(z.keys())[0]
        data = np.asarray(z[first_key], dtype=np.float32)
        print(f"[IO] Loaded npz[{first_key}]: path={tracking_file}, shape={data.shape}")
        return data

    if suf == ".pkl":
        with open(tracking_file, "rb") as f:
            obj = pickle.load(f)

        # ndarray directly
        if isinstance(obj, np.ndarray):
            data = np.asarray(obj, dtype=np.float32)
            print(f"[IO] Loaded pkl ndarray: path={tracking_file}, shape={data.shape}")
            return data

        # dict container
        if isinstance(obj, dict):
            for key in ["hand_data", "hand_3d_positions", "data", "tracks", "xyz"]:
                if key in obj:
                    data = np.asarray(obj[key], dtype=np.float32)
                    print(f"[IO] Loaded pkl dict[{key}]: path={tracking_file}, shape={data.shape}")
                    return data
            raise ValueError(f"[IO] PKL dict keys not recognized: {list(obj.keys())[:30]}")

        # list container
        if isinstance(obj, list):
            if len(obj) == 0:
                raise ValueError("[IO] Empty list in pkl.")

            # list[frame] = ndarray(21,3)
            if isinstance(obj[0], np.ndarray):
                data = np.stack([np.asarray(x) for x in obj], axis=0).astype(np.float32)
                print(f"[IO] Loaded pkl list(ndarray): path={tracking_file}, shape={data.shape}")
                return data

            # list[frame] = list[hands] = ndarray(21,3)
            if isinstance(obj[0], list):
                frames = []
                for frame_obj in obj:
                    frames.append(_select_one_hand_from_frame(frame_obj, hand_id=hand_id))
                data = np.stack(frames, axis=0).astype(np.float32)
                print(f"[IO] Loaded pkl list(list): path={tracking_file}, shape={data.shape} (selected one hand/frame)")
                return data

            raise ValueError(f"[IO] Unsupported list element type in pkl: {type(obj[0])}")

        raise ValueError(f"[IO] Unsupported pkl content type: {type(obj)}")

    raise ValueError(f"[IO] Unsupported file suffix: {suf} (expect .npy/.npz/.pkl)")


# =========================
# Calibration: load cam0->camK extrinsics
# =========================
def load_calib_extrinsics(calib_npz: Union[str, Path], view_cam: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load R{view_cam}, T{view_cam} from your multi_camera_calib.npz
    Convention (your code): X_camK = R * X_cam0 + T
    """
    calib_npz = Path(calib_npz)
    if not calib_npz.exists():
        raise FileNotFoundError(f"Calibration npz not found: {calib_npz}")

    z = np.load(str(calib_npz))
    if view_cam == 0:
        R = np.eye(3, dtype=np.float32)
        T = np.zeros(3, dtype=np.float32)
        return R, T

    keyR = f"R{view_cam}"
    keyT = f"T{view_cam}"
    if keyR not in z or keyT not in z:
        raise KeyError(f"Calibration npz missing {keyR}/{keyT}. Available keys: {list(z.keys())[:20]} ...")

    R = np.asarray(z[keyR], dtype=np.float32)
    T = np.asarray(z[keyT], dtype=np.float32).reshape(3)
    if R.shape != (3, 3):
        raise ValueError(f"{keyR} shape must be (3,3), got {R.shape}")
    if T.shape != (3,):
        raise ValueError(f"{keyT} shape must be (3,), got {T.shape}")
    return R, T


def transform_cam0_to_camk(hand_data_cam0: np.ndarray, R0k: np.ndarray, T0k: np.ndarray) -> np.ndarray:
    """
    hand_data_cam0: (T,21,3) in cam0
    Return: (T,21,3) in camK
    Xk = R0k * X0 + T0k
    """
    P0 = hand_data_cam0.reshape(-1, 3).astype(np.float32)
    Pk = (R0k @ P0.T).T + T0k.reshape(1, 3)
    return Pk.reshape(hand_data_cam0.shape).astype(np.float32)


def cam_to_mpl_coords(hand_data_cam: np.ndarray) -> np.ndarray:
    """
    Map OpenCV camera coords (x right, y down, z forward)
    -> Matplotlib-friendly coords (x, z, -y) so that "up" roughly matches image up.
    """
    P = hand_data_cam.reshape(-1, 3).astype(np.float32)
    Pm = np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1)
    return Pm.reshape(hand_data_cam.shape).astype(np.float32)


# =========================
# Stats
# =========================
def compute_statistics(hand_data: np.ndarray) -> Dict[str, Any]:
    total_frames = len(hand_data)
    valid_frames = 0
    valid_points_per_frame = []

    for frame_data in hand_data:
        if frame_data.shape != (21, 3):
            continue
        valid_mask = ~np.isnan(frame_data).any(axis=1)
        valid_count = int(valid_mask.sum())
        if valid_count > 0:
            valid_frames += 1
            valid_points_per_frame.append(valid_count)

    stats: Dict[str, Any] = {
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "invalid_frames": total_frames - valid_frames,
        "tracking_rate": valid_frames / total_frames if total_frames > 0 else 0.0,
    }

    if valid_points_per_frame:
        stats["avg_valid_points"] = float(np.mean(valid_points_per_frame))
        stats["min_valid_points"] = int(np.min(valid_points_per_frame))
        stats["max_valid_points"] = int(np.max(valid_points_per_frame))

    return stats


# =========================
# Denoise helpers
# =========================
def _interp_nan_1d(x: np.ndarray) -> np.ndarray:
    n = len(x)
    is_ok = ~np.isnan(x)
    if is_ok.all():
        return x
    if not is_ok.any():
        return x
    idx = np.arange(n)
    x_interp = x.copy()
    x_interp[~is_ok] = np.interp(idx[~is_ok], idx[is_ok], x[is_ok])
    first, last = np.where(is_ok)[0][0], np.where(is_ok)[0][-1]
    x_interp[:first] = x_interp[first]
    x_interp[last + 1:] = x_interp[last]
    return x_interp


def _interp_nan_3d(seq: np.ndarray) -> np.ndarray:
    out = seq.copy()
    for d in range(3):
        out[:, d] = _interp_nan_1d(out[:, d])
    return out


def temporal_median_filter(seq: np.ndarray, k: int = 3) -> np.ndarray:
    assert k % 2 == 1 and k >= 3
    T = seq.shape[0]
    tmp = _interp_nan_3d(seq)
    out = np.empty_like(tmp)
    half = k // 2
    for t in range(T):
        l, r = max(0, t - half), min(T, t + half + 1)
        window = tmp[l:r]
        out[t] = np.median(window, axis=0)
    return out


class OneEuroFilter1D:
    def __init__(self, freq, min_cutoff=1.0, beta=0.0, dcutoff=1.0):
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.dcutoff = float(dcutoff)
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x):
        if x is None or np.isnan(x):
            return self.x_prev if self.x_prev is not None else np.nan
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.dcutoff)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


def one_euro_filter_3d(seq: np.ndarray, fps: float,
                       min_cutoff=1.0, beta=0.02, dcutoff=1.0) -> np.ndarray:
    fx, fy, fz = (OneEuroFilter1D(fps, min_cutoff, beta, dcutoff),
                  OneEuroFilter1D(fps, min_cutoff, beta, dcutoff),
                  OneEuroFilter1D(fps, min_cutoff, beta, dcutoff))
    out = np.empty_like(seq)
    for t in range(seq.shape[0]):
        v = seq[t]
        if np.isnan(v).any():
            out[t] = v
        else:
            out[t, 0] = fx.filter(v[0])
            out[t, 1] = fy.filter(v[1])
            out[t, 2] = fz.filter(v[2])
    return out


def velocity_outlier_reject(seq: np.ndarray, fps: float,
                            max_speed: float = 3.0) -> np.ndarray:
    """
    max_speed: units/s
    step threshold per frame = max_speed/fps
    """
    out = seq.copy()
    thr = (max_speed / fps)
    for t in range(1, len(seq)):
        if np.isnan(out[t]).any() or np.isnan(out[t - 1]).any():
            continue
        step = np.linalg.norm(out[t] - out[t - 1])
        if step > thr:
            out[t] = out[t - 1]
    return out


def denoise_hand_tracks(hand_data: np.ndarray, fps: float = 30.0,
                        median_k: int = 5,
                        max_speed: float = 5.0,
                        euro_min_cutoff: float = 2.0,
                        euro_beta: float = 0.02) -> np.ndarray:
    median_k = max(3, median_k if median_k % 2 == 1 else median_k + 1)

    out = hand_data.copy()
    for j in range(21):
        seq = out[:, j, :]
        seq1 = _interp_nan_3d(seq)
        seq2 = velocity_outlier_reject(seq1, fps=fps, max_speed=max_speed)
        seq3 = temporal_median_filter(seq2, k=median_k)
        seq4 = one_euro_filter_3d(seq3, fps=fps, min_cutoff=euro_min_cutoff, beta=euro_beta)
        seq5 = _interp_nan_3d(seq4)
        out[:, j, :] = seq5
    return out


# =========================
# Visualization
# =========================
def visualize_3d_trajectory(
    hand_data: np.ndarray,
    output_path: Optional[Union[str, Path]] = None,
    fps: int = 30,
    show_window_if_no_output: bool = True,
    elev: float = 0.0,
    azim: float = -90.0,
):
    fig = plt.figure(figsize=(12, 10), dpi=120)
    ax3d = fig.add_subplot(111, projection='3d')

    all_valid_points = []
    for frame_data in hand_data:
        if frame_data.shape == (21, 3):
            valid_mask = ~np.isnan(frame_data).any(axis=1)
            if valid_mask.any():
                all_valid_points.append(frame_data[valid_mask])

    if not all_valid_points:
        print("[Viz] Warning: No valid 3D points found for visualization")
        plt.close(fig)
        return

    all_valid_points = np.vstack(all_valid_points)

    center = np.mean(all_valid_points, axis=0)
    ranges = np.ptp(all_valid_points, axis=0)
    half_range = max(ranges.max() / 2, 0.1)

    xlim = (center[0] - half_range, center[0] + half_range)
    ylim = (center[1] - half_range, center[1] + half_range)
    zlim = (center[2] - half_range, center[2] + half_range)

    lines = []
    points = None

    def init_axes():
        ax3d.set_xlim(*xlim)
        ax3d.set_ylim(*ylim)
        ax3d.set_zlim(*zlim)
        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Y')
        ax3d.set_zlabel('Z')
        ax3d.set_autoscale_on(False)

        # 让比例更像真实空间（matplotlib>=3.3）
        try:
            ax3d.set_box_aspect([1, 1, 1])
        except Exception:
            pass

        ax3d.view_init(elev=float(elev), azim=float(azim))

    init_axes()

    def draw_frame(frame_idx: int):
        nonlocal points, lines

        if points is not None:
            points.remove()
        for line in lines:
            line.remove()
        lines = []

        frame_data = hand_data[frame_idx]
        if frame_data.shape != (21, 3):
            ax3d.set_title(f'Frame {frame_idx}: Invalid data shape {frame_data.shape}')
            return

        valid_mask = ~np.isnan(frame_data).any(axis=1)
        valid_count = int(valid_mask.sum())

        if valid_count == 0:
            ax3d.set_title(f'Frame {frame_idx}: No valid points')
            return

        valid_points = frame_data[valid_mask]
        points = ax3d.scatter(
            valid_points[:, 0], valid_points[:, 1], valid_points[:, 2],
            c='red', s=50, alpha=0.8
        )

        for start, end in HAND_CONNECTIONS:
            if valid_mask[start] and valid_mask[end]:
                line = ax3d.plot(
                    [frame_data[start, 0], frame_data[end, 0]],
                    [frame_data[start, 1], frame_data[end, 1]],
                    [frame_data[start, 2], frame_data[end, 2]],
                    'b-', linewidth=2
                )
                lines.extend(line)

        ax3d.set_title(f'Frame {frame_idx}: {valid_count}/21 valid points')

    # --------- Save or show ----------
    if output_path is None or str(output_path).strip() == "":
        if show_window_if_no_output:
            def _update(i):
                draw_frame(i)
                return []

            anim = FuncAnimation(fig, _update, frames=len(hand_data), interval=1000 / fps, blit=False)
            plt.show()
        plt.close(fig)
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    print(f"[Viz] Saving 3D animation -> {output_path}")

    # GIF
    if suffix == ".gif":
        try:
            from matplotlib.animation import PillowWriter

            def _update(i):
                draw_frame(i)
                return []

            anim = FuncAnimation(fig, _update, frames=len(hand_data), interval=1000 / fps, blit=False)
            anim.save(str(output_path), writer=PillowWriter(fps=fps))
            print("[Viz] Saved GIF.")
        except Exception as e:
            print(f"[Viz] PillowWriter failed: {e}")
        plt.close(fig)
        return

    # MP4/AVI via OpenCV VideoWriter (no ffmpeg required)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    def _try_open_writer(path: Path, fourcc_str: str):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
        return vw if vw.isOpened() else None

    writer = None
    out_path_real = output_path

    if suffix == ".mp4":
        writer = _try_open_writer(output_path, "mp4v")
        if writer is None:
            out_path_real = output_path.with_suffix(".avi")
            writer = _try_open_writer(out_path_real, "XVID")
    else:
        writer = _try_open_writer(output_path, "XVID")
        if writer is None:
            out_path_real = output_path.with_suffix(".mp4")
            writer = _try_open_writer(out_path_real, "mp4v")

    if writer is None:
        print("[Viz] OpenCV VideoWriter failed. Try output .avi (XVID) or install ffmpeg.")
        plt.close(fig)
        return

    try:
        for i in range(len(hand_data)):
            draw_frame(i)
            fig.canvas.draw()

            buf = np.asarray(fig.canvas.buffer_rgba())  # (H, W, 4) RGBA uint8
            bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)

        writer.release()
        print(f"[Viz] Saved video -> {out_path_real}")
    except Exception as e:
        try:
            writer.release()
        except Exception:
            pass
        print(f"[Viz] Failed while writing video: {e}")

    plt.close(fig)


# =========================
# CLI
# =========================
def build_parser():
    p = argparse.ArgumentParser(
        description="Evaluate and visualize 3D hand tracking results (reads npy/npz/pkl; supports multi pkl)."
    )

    p.add_argument("--in", dest="tracking_file", type=str, required=True,
                   help="Input tracking file: .npy/.npz/.pkl (multi pkl supported)")
    p.add_argument("--hand-id", type=int, default=-1,
                   help="For multi-hand pkl: choose fixed hand index per frame. -1 => auto select best (default)")
    p.add_argument("--out-video", type=str, default="",
                   help="Output video path (.mp4/.avi/.gif). Empty => no save.")
    p.add_argument("--out-npy", type=str, default="",
                   help="Optional: save (denoised) selected-hand tracking to this npy path.")
    p.add_argument("--fps", type=int, default=30, help="FPS for output video and filters")
    p.add_argument("--show-stats", action="store_true", help="Print tracking statistics")
    p.add_argument("--show", action="store_true",
                   help="If no --out-video, show animation window (local only).")

    # --- camera-like view controls ---
    p.add_argument("--camera-view", action="store_true",
                   help="Transform points from cam0 to --view-cam using calibration, then map to matplotlib coords and set view.")
    p.add_argument("--calib-file", type=str, default="output_0106_4up/calibration/multi_camera_calib.npz",
                   help="Calibration npz path containing R{i},T{i} (cam0->cami).")
    p.add_argument("--view-cam", type=int, default=1,
                   help="Which camera index to match (use R{idx},T{idx}). Default: 1")
    p.add_argument("--elev", type=float, default=0.0,
                   help="Matplotlib elev for 3D view_init (used mainly with --camera-view).")
    p.add_argument("--azim", type=float, default=0.0,
                   help="Matplotlib azim for 3D view_init (used mainly with --camera-view).")

    try:
        p.add_argument("--denoise", action=argparse.BooleanOptionalAction,
                       default=True,
                       help="Enable/disable denoising (default: enabled). Use --no-denoise to disable.")
    except Exception:
        p.add_argument("--no-denoise", action="store_true",
                       help="Disable denoising (legacy argparse).")

    p.add_argument("--median-k", type=int, default=5, help="Temporal median window (odd >=3)")
    p.add_argument("--max-speed", type=float, default=20.0, help="Max speed (units/s) for outlier rejection")
    p.add_argument("--euro-min-cutoff", type=float, default=2.0, help="One-Euro min cutoff")
    p.add_argument("--euro-beta", type=float, default=0.02, help="One-Euro beta (responsiveness to motion)")

    # optional: trim frames
    p.add_argument("--start", type=int, default=0, help="Start frame index (inclusive)")
    p.add_argument("--end", type=int, default=-1, help="End frame index (exclusive). -1 means until end.")

    return p


def main():
    args = build_parser().parse_args()

    tracking_path = Path(args.tracking_file)
    print(f"[Main] Loading: {tracking_path}")

    hand_data = load_hand_data(tracking_path, hand_id=args.hand_id)
    hand_data = hand_data[20:,:,:]
    # slice frames if needed
    s = max(0, int(args.start))
    e = int(args.end)
    if e is None or e < 0:
        hand_data = hand_data[s:]
    else:
        hand_data = hand_data[s:e]
    print(f"[Main] Data shape after slice: {hand_data.shape}")

    # quick check
    valid_frames = 0
    for frame in hand_data:
        if frame.shape == (21, 3) and not np.all(np.isnan(frame)):
            valid_frames += 1
    print(f"[Main] Valid frames: {valid_frames}/{len(hand_data)} ({(valid_frames/len(hand_data)*100.0):.1f}%)")

    if valid_frames == 0:
        print("[Main] ERROR: No valid 3D tracking data found!")
        return

    if args.show_stats:
        stats = compute_statistics(hand_data)
        print("\n" + "=" * 70)
        print("Tracking Statistics")
        print("=" * 70)
        for k, v in stats.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # denoise flag
    denoise_flag = getattr(args, "denoise", None)
    if denoise_flag is None:
        denoise_flag = not getattr(args, "no_denoise", False)

    if denoise_flag:
        print("[Main] Denoising ON")
        hand_data = denoise_hand_tracks(
            hand_data,
            fps=float(args.fps),
            median_k=int(args.median_k),
            max_speed=float(args.max_speed),
            euro_min_cutoff=float(args.euro_min_cutoff),
            euro_beta=float(args.euro_beta),
        )
        print("[Main] Denoising done.")
    else:
        print("[Main] Denoising OFF")

    # optional: transform to camera-like view
    elev = float(args.elev)
    azim = float(args.azim)

    if args.camera_view:
        print(f"[Main] Camera-view ON: target camera = {args.view_cam}, calib={args.calib_file}")
        R0k, T0k = load_calib_extrinsics(args.calib_file, int(args.view_cam))
        hand_camk = transform_cam0_to_camk(hand_data, R0k, T0k)   # now in camK coords
        hand_data = cam_to_mpl_coords(hand_camk)                 # mapped to mpl coords

        # 提醒：如果左右镜像了，改 azim 符号即可（-90 <-> +90）
        print(f"[Main] Using view_init(elev={elev}, azim={azim}). "
              f"If left/right flipped, try --azim {(-azim):.1f}")

    # save npy
    if args.out_npy.strip():
        out_npy = Path(args.out_npy)
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out_npy), hand_data.astype(np.float32))
        print(f"[Main] Saved npy -> {out_npy} (shape={hand_data.shape})")

    # visualize
    out_video = args.out_video.strip()
    if out_video:
        visualize_3d_trajectory(hand_data, output_path=out_video, fps=int(args.fps), elev=elev, azim=azim)
    else:
        visualize_3d_trajectory(
            hand_data,
            output_path=None,
            fps=int(args.fps),
            show_window_if_no_output=bool(args.show),
            elev=elev,
            azim=azim,
        )

    print("[Main] Done.")


if __name__ == "__main__":
    main()
