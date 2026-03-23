import argparse
import pickle
from itertools import combinations, product
from pathlib import Path
from typing import List, Sequence, Tuple, Optional, Dict

import cv2
import numpy as np

from video_utils import discover_sequence_videos, discover_videos_in_dir

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CALIB_FILE = BASE_DIR / "output" / "calibration" / "multi_camera_calib.npz"
DEFAULT_TRACKING_DIR = BASE_DIR / "output" / "tracking"
REPROJ_REJECTION_PX = 5.0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

camera_rvecs: List[np.ndarray] = []
camera_tvecs: List[np.ndarray] = []
K: List[np.ndarray] = []
D: List[np.ndarray] = []


def draw_hand_landmarks(frame_bgr, pts, color):
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] < 21:
        return

    for start, end in HAND_CONNECTIONS:
        if np.any(np.isnan(pts[[start, end]])):
            continue
        p1 = tuple(int(v) for v in pts[start])
        p2 = tuple(int(v) for v in pts[end])
        cv2.line(frame_bgr, p1, p2, color, 2, lineType=cv2.LINE_AA)

    for x, y in pts:
        if np.isnan(x) or np.isnan(y):
            continue
        cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1, lineType=cv2.LINE_AA)


def _finite_difference_jacobian_hand(
    x: np.ndarray,
    func,
    fx: np.ndarray = None,
    eps: float = 1e-6,
) -> np.ndarray:
    if fx is None:
        fx = func(x)
    J = np.zeros((fx.size, x.size), dtype=np.float64)
    for idx in range(x.size):
        x_step = x.copy()
        x_step[idx] += eps
        fx_step = func(x_step)
        J[:, idx] = (fx_step - fx) / eps
    return J


def _levenberg_marquardt_hand(
    x0: np.ndarray,
    residual_func,
    max_iter: int = 10,
    damping: float = 1e-3,
    grad_tol: float = 1e-6,
    step_tol: float = 1e-6,
) -> np.ndarray:
    x = x0.astype(np.float64, copy=True)
    lam = damping

    for _ in range(max_iter):
        fx = residual_func(x)
        J = _finite_difference_jacobian_hand(x, residual_func, fx)
        JTJ = J.T @ J
        g = J.T @ fx

        if np.linalg.norm(g, ord=np.inf) < grad_tol:
            break

        H = JTJ + lam * np.eye(x.size, dtype=np.float64)
        try:
            delta = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        if np.linalg.norm(delta) < step_tol:
            break

        candidate = x + delta
        fx_candidate = residual_func(candidate)

        if np.linalg.norm(fx_candidate) < np.linalg.norm(fx):
            x = candidate
            lam = max(lam * 0.5, 1e-6)
        else:
            lam *= 2.0

    return x


def refine_hand_bundle(points_3d: np.ndarray, detections, camera_indices) -> np.ndarray:
    if len(camera_indices) < 2:
        return points_3d

    obs_points = [np.asarray(det[0], dtype=np.float64) for det in detections]
    weights = [max(float(det[3]), 1e-6) for det in detections]

    def residual(params: np.ndarray) -> np.ndarray:
        pts_world = params.reshape(-1, 3)
        residuals = []
        for obs, w, cam_idx in zip(obs_points, weights, camera_indices):
            proj, _ = cv2.projectPoints(
                pts_world,
                camera_rvecs[cam_idx],
                camera_tvecs[cam_idx],
                K[cam_idx],
                D[cam_idx],
            )
            diff = (proj.reshape(-1, 2) - obs)
            residuals.append((diff * np.sqrt(w)).reshape(-1))
        return np.concatenate(residuals)

    x0 = points_3d.reshape(-1)
    refined = _levenberg_marquardt_hand(x0, residual, max_iter=8)
    return refined.reshape(points_3d.shape)


# ============================
# Epipolar utils (NEW)
# ============================

def _skew(t: np.ndarray) -> np.ndarray:
    t = t.reshape(3)
    return np.array([
        [0, -t[2], t[1]],
        [t[2], 0, -t[0]],
        [-t[1], t[0], 0]
    ], dtype=np.float64)


def compute_fundamental_from_calib(
    Ki: np.ndarray, Kj: np.ndarray,
    Ri: np.ndarray, Rj: np.ndarray,
    Ti: np.ndarray, Tj: np.ndarray
) -> np.ndarray:
    """
    Ri, Ti: camera i extrinsic mapping world -> cam_i:
        X_cam = Ri X_world + Ti
    """
    Ri = Ri.astype(np.float64)
    Rj = Rj.astype(np.float64)
    Ti = Ti.reshape(3).astype(np.float64)
    Tj = Tj.reshape(3).astype(np.float64)

    # relative pose from cam i to cam j:  X_j = R_rel X_i + t_rel
    R_rel = Rj @ Ri.T
    t_rel = Tj - R_rel @ Ti

    E = _skew(t_rel) @ R_rel
    F = np.linalg.inv(Kj).T @ E @ np.linalg.inv(Ki)
    return F


def symmetric_epipolar_distance_px(
    pi: np.ndarray, pj: np.ndarray, F: np.ndarray
) -> float:
    """
    pi, pj: (2,) pixel coords (NOT undistorted), use homogeneous 3-vector
    return: symmetric epipolar distance in pixels (max of two point-to-line distances)
    """
    if np.any(np.isnan(pi)) or np.any(np.isnan(pj)):
        return np.nan

    xi = np.array([pi[0], pi[1], 1.0], dtype=np.float64)
    xj = np.array([pj[0], pj[1], 1.0], dtype=np.float64)

    # line in j: l_j = F * x_i
    lj = F @ xi
    denom_j = np.hypot(lj[0], lj[1])
    dj = np.abs(xj @ lj) / denom_j if denom_j > 1e-12 else np.inf

    # line in i: l_i = F^T * x_j
    li = F.T @ xj
    denom_i = np.hypot(li[0], li[1])
    di = np.abs(xi @ li) / denom_i if denom_i > 1e-12 else np.inf

    return float(max(di, dj))


def combo_epipolar_error(
    dets_by_cam: List[Tuple[np.ndarray, float]],  # [(pts(21,2), conf), ...]
    cam_indices: List[int],
    F_map: Dict[Tuple[int, int], np.ndarray],
    per_kp_reduce: str = "mean",
) -> float:
    """
    Compute average symmetric epipolar distance over all keypoints and all camera pairs.
    """
    kp_count = 21
    dists = []

    for a, b in combinations(range(len(cam_indices)), 2):
        ca = cam_indices[a]
        cb = cam_indices[b]
        F = F_map[(min(ca, cb), max(ca, cb))]

        pts_a, _ = dets_by_cam[a]
        pts_b, _ = dets_by_cam[b]

        for k in range(kp_count):
            da = symmetric_epipolar_distance_px(pts_a[k], pts_b[k], F)
            if np.isfinite(da):
                dists.append(da)

    if not dists:
        return float("inf")

    dists = np.asarray(dists, dtype=np.float64)
    if per_kp_reduce == "median":
        return float(np.median(dists))
    return float(np.mean(dists))


# ============================
# Triangulation
# ============================

def triangulate_point_pair(pt1, pt2, K1, D1, K2, D2, R_rel, T_rel):
    pt1_norm = cv2.undistortPoints(pt1.reshape(1, 1, 2), K1, D1).reshape(2)
    pt2_norm = cv2.undistortPoints(pt2.reshape(1, 1, 2), K2, D2).reshape(2)

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R_rel, T_rel.reshape(3, 1)])

    point_4d = cv2.triangulatePoints(
        P1, P2,
        pt1_norm.reshape(2, 1),
        pt2_norm.reshape(2, 1)
    )

    if np.isclose(point_4d[3], 0.0):
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    point_3d = (point_4d[:3] / point_4d[3]).flatten()
    return point_3d


def triangulate_hand_multi_view(hand_detections, camera_indices, K, D, R, T):
    if len(camera_indices) < 2:
        return None

    num_landmarks = 21
    points_3d = np.zeros((num_landmarks, 3), dtype=np.float64)

    detection_data = []
    for detection, cam_idx in zip(hand_detections, camera_indices):
        pts_2d = np.asarray(detection[0], dtype=np.float64)
        score = max(float(detection[3]), 1e-6)
        undistorted = cv2.undistortPoints(
            pts_2d.reshape(-1, 1, 2),
            K[cam_idx],
            D[cam_idx]
        ).reshape(-1, 2)

        R_cam = R[cam_idx]
        T_cam = T[cam_idx].reshape(3, 1)
        P = np.hstack([R_cam, T_cam])
        center = np.zeros(3, dtype=np.float64) if cam_idx == 0 else -R_cam.T @ T[cam_idx].reshape(3)

        detection_data.append({
            "proj": P,
            "norm": undistorted,
            "weight": np.sqrt(score),
            "orig": pts_2d,
            "K": K[cam_idx],
            "R": R_cam,
            "T": T_cam.reshape(3),
            "center": center,
            "cam_idx": cam_idx,
        })

    min_angle = np.deg2rad(1.0)  # 这个还是保留：避免几乎共线视角导致三角化数值不稳定
    EPIPOLAR_THRESHOLD = 3.0     # 这个也保留：用于每个关键点挑最靠谱的pair

    def compute_fundamental_matrix(data_i, data_j):
        R_rel = data_j["R"] @ data_i["R"].T
        t_rel = data_j["T"] - R_rel @ data_i["T"]
        E = _skew(t_rel) @ R_rel
        F = np.linalg.inv(data_j["K"]).T @ E @ np.linalg.inv(data_i["K"])
        return F

    F_matrices = {}
    for idx_i, idx_j in combinations(range(len(detection_data)), 2):
        F = compute_fundamental_matrix(detection_data[idx_i], detection_data[idx_j])
        F_matrices[(idx_i, idx_j)] = F

    def compute_epipolar_distance_for_point(data_i, data_j, lm_idx, F):
        pt_i_orig = np.append(data_i["orig"][lm_idx], 1.0)
        pt_j_orig = np.append(data_j["orig"][lm_idx], 1.0)

        epipolar_line_j = F @ pt_i_orig
        denom_j = np.hypot(epipolar_line_j[0], epipolar_line_j[1])
        dist_j = abs(pt_j_orig @ epipolar_line_j) / denom_j if denom_j > 1e-8 else np.inf

        epipolar_line_i = F.T @ pt_j_orig
        denom_i = np.hypot(epipolar_line_i[0], epipolar_line_i[1])
        dist_i = abs(pt_i_orig @ epipolar_line_i) / denom_i if denom_i > 1e-8 else np.inf

        return max(dist_i, dist_j)

    def triangulate_pairs_filtered(valid_indices, lm_idx):
        candidates = []
        pair_weights = []

        for idx_i, idx_j in combinations(valid_indices, 2):
            data_i = detection_data[idx_i]
            data_j = detection_data[idx_j]

            pt_i = data_i["norm"][lm_idx]
            pt_j = data_j["norm"][lm_idx]
            P_i = data_i["proj"]
            P_j = data_j["proj"]

            point_h = cv2.triangulatePoints(
                P_i, P_j,
                pt_i.reshape(2, 1),
                pt_j.reshape(2, 1)
            )
            if np.isclose(point_h[3], 0.0):
                continue

            point = (point_h[:3] / point_h[3]).flatten()

            vec_i = point - data_i["center"]
            vec_j = point - data_j["center"]
            norm_i = np.linalg.norm(vec_i)
            norm_j = np.linalg.norm(vec_j)
            if norm_i < 1e-6 or norm_j < 1e-6:
                continue

            cos_angle = np.clip(np.dot(vec_i, vec_j) / (norm_i * norm_j), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            if angle < min_angle:
                continue

            F = F_matrices[(min(idx_i, idx_j), max(idx_i, idx_j))]
            epi_dist = compute_epipolar_distance_for_point(data_i, data_j, lm_idx, F)
            epi_weight = 1.0 / (1.0 + epi_dist)

            weight = (np.sin(angle) ** 2) * data_i["weight"] * data_j["weight"] * epi_weight
            candidates.append(point)
            pair_weights.append(weight)

        if candidates and np.sum(pair_weights) > 0:
            return np.average(np.stack(candidates), axis=0, weights=pair_weights)
        return None

    def triangulate_svd_filtered(valid_indices, lm_idx):
        rows = []
        for idx in valid_indices:
            data = detection_data[idx]
            x, y = data["norm"][lm_idx]
            P = data["proj"]
            w = data["weight"]
            rows.append(w * (x * P[2] - P[0]))
            rows.append(w * (y * P[2] - P[1]))

        if len(rows) < 4:
            return None

        A = np.stack(rows)
        try:
            _, _, Vt = np.linalg.svd(A)
        except np.linalg.LinAlgError:
            return None

        X = Vt[-1]
        if np.isclose(X[3], 0):
            return None
        return X[:3] / X[3]

    def filter_cameras_by_epipolar(lm_idx):
        n_cams = len(detection_data)
        if n_cams < 2:
            return list(range(n_cams))

        pair_scores = []
        for idx_i, idx_j in combinations(range(n_cams), 2):
            data_i = detection_data[idx_i]
            data_j = detection_data[idx_j]
            F = F_matrices[(idx_i, idx_j)]
            epi_dist = compute_epipolar_distance_for_point(data_i, data_j, lm_idx, F)

            pt_i = data_i["norm"][lm_idx]
            pt_j = data_j["norm"][lm_idx]
            point_h = cv2.triangulatePoints(
                data_i["proj"], data_j["proj"],
                pt_i.reshape(2, 1), pt_j.reshape(2, 1)
            )

            angle = 0.0
            if not np.isclose(point_h[3], 0.0):
                point = (point_h[:3] / point_h[3]).flatten()
                vec_i = point - data_i["center"]
                vec_j = point - data_j["center"]
                norm_i = np.linalg.norm(vec_i)
                norm_j = np.linalg.norm(vec_j)
                if norm_i > 1e-6 and norm_j > 1e-6:
                    cos_angle = np.clip(np.dot(vec_i, vec_j) / (norm_i * norm_j), -1.0, 1.0)
                    angle = np.arccos(cos_angle)

            # “好pair”：极线误差小 + 夹角大
            if epi_dist < EPIPOLAR_THRESHOLD:
                score = (np.sin(angle) ** 2) / (1.0 + epi_dist)
            else:
                score = -np.inf

            pair_scores.append({
                "pair": (idx_i, idx_j),
                "score": score,
                "epi_dist": epi_dist,
                "angle": np.rad2deg(angle),
            })

        pair_scores.sort(key=lambda x: x["score"], reverse=True)
        if pair_scores and pair_scores[0]["score"] > -np.inf:
            return list(pair_scores[0]["pair"])
        pair_scores.sort(key=lambda x: x["epi_dist"])
        return list(pair_scores[0]["pair"])

    for lm_idx in range(num_landmarks):
        valid_camera_indices = filter_cameras_by_epipolar(lm_idx)
        if len(valid_camera_indices) < 2:
            return None

        point_candidate = triangulate_pairs_filtered(valid_camera_indices, lm_idx)
        if point_candidate is None:
            point_candidate = triangulate_svd_filtered(valid_camera_indices, lm_idx)
        if point_candidate is None:
            return None

        points_3d[lm_idx] = point_candidate

    points_3d = points_3d.astype(np.float64, copy=False)
    points_3d = refine_hand_bundle(points_3d, hand_detections, camera_indices)
    return points_3d


# ============================
# Matching: purely by epipolar error (NEW)
# ============================

def match_one_hand_by_epipolar(
    hands_per_camera,
    K_list, D_list, R_list, T_list,
    min_cams: int = 2,
    max_hands_per_cam: Optional[int] = None,
    reduce: str = "mean",
    debug: bool = False,
):
    """
    Return a single match:
      {
        "cameras": [cam ids used],
        "hand_indices": [index per used camera],
        "epi_error": float,
        "detections": [det per used camera],
      }
    Logic:
      - pick a camera subset with >=min_cams (prefer more cams),
      - within that subset, pick 1 detection from each cam,
      - minimize average symmetric epipolar distance over all keypoints & all pairs.
    """
    num_cams = len(hands_per_camera)

    # Precompute F for all cam pairs (pixel-domain)
    F_map = {}
    for i, j in combinations(range(num_cams), 2):
        F_map[(i, j)] = compute_fundamental_from_calib(
            K_list[i], K_list[j],
            R_list[i], R_list[j],
            T_list[i], T_list[j],
        )

    # Prepare candidate index list per cam
    cand_indices = []
    for cam in range(num_cams):
        dets = hands_per_camera[cam]
        if max_hands_per_cam is not None:
            dets = dets[:max_hands_per_cam]
        cand_indices.append(list(range(len(dets))))

    # We prefer using as many cameras as possible, so iterate subset sizes descending
    best = None

    for subset_size in range(num_cams, min_cams - 1, -1):
        for cam_subset in combinations(range(num_cams), subset_size):
            # must have >=1 det in each chosen cam
            if any(len(cand_indices[c]) == 0 for c in cam_subset):
                continue

            choices = [cand_indices[c] for c in cam_subset]
            for hand_combo in product(*choices):
                dets = []
                dets_pts_conf = []
                for cam, hi in zip(cam_subset, hand_combo):
                    det = hands_per_camera[cam][hi]
                    pts = np.asarray(det[0], dtype=np.float64)  # (21,2)
                    conf = float(det[3]) if len(det) > 3 else 1.0
                    dets.append(det)
                    dets_pts_conf.append((pts, conf))

                epi = combo_epipolar_error(
                    dets_by_cam=dets_pts_conf,
                    cam_indices=list(cam_subset),
                    F_map=F_map,
                    per_kp_reduce=reduce,
                )

                if not np.isfinite(epi):
                    continue

                if best is None or epi < best["epi_error"]:
                    best = {
                        "cameras": tuple(cam_subset),
                        "hand_indices": tuple(hand_combo),
                        "epi_error": float(epi),
                        "detections": dets,
                    }

        # if we found something using this many cams, stop (prefer more cams)
        if best is not None and len(best["cameras"]) == subset_size:
            break

    if debug:
        if best is None:
            print("  [EpiMatch] No valid combination.")
        else:
            cams = best["cameras"]
            print(f"  [EpiMatch] best cams={cams}, hand_idx={best['hand_indices']}, epi_error={best['epi_error']:.3f}px")

    return [] if best is None else [best]


# ============================
# Misc IO
# ============================

def _resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return path


def _load_detections(path: Path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if "detections" not in payload:
        raise KeyError(f"Detections file missing 'detections': {path}")
    return payload


def _resolve_video_paths(
    payload_paths: Sequence[str],
    override_dir: Optional[Path],
    num_cams: int,
    sequence: str = None,
) -> List[Path]:
    if override_dir is not None:
        return discover_videos_in_dir(override_dir, limit=num_cams)

    resolved = []
    for p in payload_paths or []:
        path = Path(p)
        if not path.is_absolute():
            path = BASE_DIR / path
        resolved.append(path)

    if resolved:
        return resolved

    if sequence:
        return discover_sequence_videos(BASE_DIR, sequence, limit=num_cams)

    raise ValueError("Detections file does not contain video paths; please provide --video-dir.")


def _open_video_captures(video_paths: Sequence[Path]) -> List[cv2.VideoCapture]:
    caps = []
    for idx, path in enumerate(video_paths):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {idx} video: {path}")
        caps.append(cap)
    return caps


def _read_frames(caps: Sequence[cv2.VideoCapture]) -> Tuple[List[np.ndarray], bool]:
    frames = []
    all_valid = True
    for cap in caps:
        ret, frame = cap.read()
        if not ret:
            all_valid = False
            break
        frames.append(frame)
    return frames, all_valid


def _release_caps(caps: Sequence[cv2.VideoCapture]):
    for cap in caps:
        cap.release()


def _load_calibration(calib_path: Path, num_cams: int):
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")
    data = np.load(str(calib_path))
    K_list, D_list, R_list, T_list = [], [], [], []
    for idx in range(num_cams):
        K_list.append(data[f"K{idx}"])
        D_list.append(data[f"D{idx}"])
        if idx == 0:
            R_list.append(np.eye(3, dtype=np.float64))
            T_list.append(np.zeros((3, 1), dtype=np.float64))
        else:
            R_list.append(data[f"R{idx}"])
            T_list.append(data[f"T{idx}"])
    return K_list, D_list, R_list, T_list


def _prepare_camera_vectors(R_list, T_list):
    camera_rvecs.clear()
    camera_tvecs.clear()
    for idx in range(len(R_list)):
        rvec, _ = cv2.Rodrigues(R_list[idx])
        camera_rvecs.append(rvec.reshape(3))
        camera_tvecs.append(T_list[idx].reshape(3, 1))


def _print_baselines(T_list):
    print("Camera baselines (from camera 0):")
    for idx in range(1, len(T_list)):
        baseline = np.linalg.norm(T_list[idx])
        print(f"  Camera 0 <-> Camera {idx}: {baseline * 1000:.2f} mm")


def _find_default_detections(sequence_hint: str = None) -> Optional[Path]:
    det_dir = BASE_DIR / "output" / "detections"
    if not det_dir.exists():
        return None
    candidates = []
    for path in det_dir.glob("*.pkl"):
        if sequence_hint and sequence_hint not in path.name:
            continue
        candidates.append(path)
    if not candidates:
        candidates = list(det_dir.glob("*.pkl"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


# ============================
# CLI
# ============================

parser = argparse.ArgumentParser(description="Triangulate 3D hands from cached 2D detections (epipolar-only matching).")
parser.add_argument("--detections", default=None)
parser.add_argument("--calib-file", default=str(DEFAULT_CALIB_FILE))
parser.add_argument("--video-dir", default=None, help="Used only for --display.")
parser.add_argument("--display", action="store_true")

parser.add_argument("--max-hands-total", type=int, default=1, help="max hands to output per frame (keep 1 if you want single hand)")
parser.add_argument("--max-hands-per-cam", type=int, default=None, help="limit candidates per camera to speed up combo search")
parser.add_argument("--min-cams", type=int, default=2, help="minimum cameras required for epipolar matching")
parser.add_argument("--epi-reduce", default="mean", choices=["mean", "median"], help="reduce for epipolar distances")

parser.add_argument("--debug-matching", action="store_true")
parser.add_argument("--output-dir", default=str(DEFAULT_TRACKING_DIR))
parser.add_argument("--output-prefix", default="hand")

parser.add_argument("--output-multi-name", default=None)
parser.add_argument("--output-single-name", default=None)

# save final 3D
parser.add_argument("--output-filtered-name", default=None)
save_multi_group = parser.add_mutually_exclusive_group()
save_multi_group.add_argument("--save-multi", action="store_true", dest="save_multi")
save_multi_group.add_argument("--no-save-multi", action="store_false", dest="save_multi")
parser.set_defaults(save_multi=True)

save_single_group = parser.add_mutually_exclusive_group()
save_single_group.add_argument("--save-single", action="store_true", dest="save_single")
save_single_group.add_argument("--no-save-single", action="store_false", dest="save_single")
parser.set_defaults(save_single=True)

save_filtered_group = parser.add_mutually_exclusive_group()
save_filtered_group.add_argument("--save-filtered", action="store_true", dest="save_filtered")
save_filtered_group.add_argument("--no-save-filtered", action="store_false", dest="save_filtered")
parser.set_defaults(save_filtered=True)

parser.add_argument("--reproj-rejection", type=float, default=REPROJ_REJECTION_PX)


def main():
    global REPROJ_REJECTION_PX, K, D
    args = parser.parse_args()
    REPROJ_REJECTION_PX = float(args.reproj_rejection)

    # ---- detections input ----
    if args.detections is not None:
        detection_path = _resolve_path(args.detections)
    else:
        auto_path = _find_default_detections()
        if auto_path is None:
            raise FileNotFoundError("No detections found under output/detections; pass --detections.")
        detection_path = auto_path
        print(f"[Auto] Using detections: {detection_path}")

    detections_payload = _load_detections(detection_path)
    detections_frames = detections_payload["detections"]
    frame_count = len(detections_frames)
    if frame_count == 0:
        raise RuntimeError(f"No frames stored in detections file: {detection_path}")

    num_cams = detections_payload.get("num_cams", len(detections_frames[0]))
    sequence_name = detections_payload.get("sequence", "hand")

    # ---- calib input ----
    calib_path = _resolve_path(args.calib_file)
    print(f"Loading calibration from {calib_path}")
    K_list, D_list, R_list, T_list = _load_calibration(calib_path, num_cams)
    _prepare_camera_vectors(R_list, T_list)
    _print_baselines(T_list)

    # ---- optional display video input ----
    display_caps = None
    if args.display:
        video_override = _resolve_path(args.video_dir) if args.video_dir else None
        video_paths = _resolve_video_paths(
            detections_payload.get("video_paths", []),
            video_override,
            num_cams,
            sequence=detections_payload.get("sequence"),
        )
        try:
            display_caps = _open_video_captures(video_paths)
        except Exception as exc:
            print(f"[Warn] Could not open videos for display ({exc}); continuing without visualization.")
            display_caps = None
            cv2.destroyAllWindows()

    print(f"\nTriangulating {frame_count} frames for sequence '{sequence_name}'")
    print("=" * 70)

    K = K_list
    D = D_list

    max_hands_total = max(1, int(args.max_hands_total))
    prev_frame_hands_3d = []
    all_frames_3d = []

    filtered_3d = np.full((frame_count, max_hands_total, 21, 3), np.nan, dtype=np.float32)

    successful_detections = 0
    no_detections = 0
    processed_frames = 0
    quit_requested = False

    for frame_idx, hands_per_camera in enumerate(detections_frames):
        if len(hands_per_camera) != num_cams:
            raise ValueError(f"Frame {frame_idx} has {len(hands_per_camera)} cams, expected {num_cams}")

        frames = None
        if display_caps is not None:
            frames, ok = _read_frames(display_caps)
            if not ok:
                print("[Warn] Video playback ended early; disabling display.")
                _release_caps(display_caps)
                display_caps = None
                cv2.destroyAllWindows()
                frames = None

        if args.debug_matching:
            print(f"\n[Frame {frame_idx}]")

        # NEW: match only by epipolar error (no "score" any more)
        matches = match_one_hand_by_epipolar(
            hands_per_camera,
            K_list, D_list, R_list, T_list,
            min_cams=max(2, int(args.min_cams)),
            max_hands_per_cam=args.max_hands_per_cam,
            reduce=args.epi_reduce,
            debug=args.debug_matching,
        )

        frame_hands_3d = []

        if matches:
            # you asked mainly for 1 hand; keep behavior consistent
            for match_idx, match in enumerate(matches[:max_hands_total]):
                points_3d = triangulate_hand_multi_view(
                    match["detections"],
                    list(match["cameras"]),
                    K_list, D_list, R_list, T_list,
                )
                if points_3d is None:
                    continue

                frame_hands_3d.append(points_3d)
                filtered_3d[frame_idx, match_idx] = points_3d.astype(np.float32)

                wrist_3d = points_3d[0]
                print(
                    f"[Frame {frame_idx:04d}] Hand {match_idx + 1}: "
                    f"({wrist_3d[0]:.3f}, {wrist_3d[1]:.3f}, {wrist_3d[2]:.3f}) "
                    f"[cams={match['cameras']}] epi={match['epi_error']:.3f}px"
                )

                if frames is not None and args.display:
                    color = (0, 255, 0)
                    for cam_idx in range(num_cams):
                        frame = frames[cam_idx]
                        if cam_idx in match["cameras"]:
                            det_pos = list(match["cameras"]).index(cam_idx)
                            pts_2d_orig, _, _, _ = match["detections"][det_pos]
                            draw_hand_landmarks(frame, pts_2d_orig, color)

                        # reprojection (red points)
                        try:
                            pts_2d_reproj, _ = cv2.projectPoints(
                                points_3d,
                                camera_rvecs[cam_idx],
                                camera_tvecs[cam_idx],
                                K_list[cam_idx],
                                D_list[cam_idx],
                            )
                            pts_2d_reproj = pts_2d_reproj.reshape(-1, 2)
                            for pt in pts_2d_reproj:
                                if not np.any(np.isnan(pt)):
                                    cv2.circle(frame, (int(pt[0]), int(pt[1])),
                                               4, (0, 0, 255), -1, lineType=cv2.LINE_AA)
                        except Exception:
                            pass

            if frame_hands_3d:
                successful_detections += 1
            else:
                no_detections += 1
        else:
            no_detections += 1

        if frames is not None and args.display:
            vis_frames = []
            for cam_idx in range(num_cams):
                frame = frames[cam_idx].copy()
                cv2.putText(
                    frame,
                    f"{len(frame_hands_3d)} hand(s) | Cam {cam_idx} | Frame {frame_idx}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if frame_hands_3d else (0, 0, 255),
                    2,
                )
                frame_resized = cv2.resize(frame, (640, 480))
                vis_frames.append(frame_resized)

            while len(vis_frames) < 4:
                vis_frames.append(np.zeros((480, 640, 3), dtype=np.uint8))

            top_row = np.hstack((vis_frames[0], vis_frames[1]))
            bottom_row = np.hstack((vis_frames[2], vis_frames[3]))
            merged = np.vstack((top_row, bottom_row))

            cv2.imshow("Multi-Camera View (Green=2D, Red=Reproj)", merged)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                quit_requested = True

        all_frames_3d.append(frame_hands_3d)
        prev_frame_hands_3d = frame_hands_3d
        processed_frames += 1

        if quit_requested:
            print("\n[Display] Early stop requested by user.")
            break

    if display_caps is not None:
        _release_caps(display_caps)
    cv2.destroyAllWindows()

    print(f"\n{'=' * 70}")
    print(f"{num_cams}-Camera Tracking Summary ({processed_frames} frames processed):")
    if processed_frames > 0:
        print(f"  Frames with hands: {successful_detections} ({successful_detections / processed_frames * 100:.1f}%)")
        print(f"  Frames with no matches: {no_detections} ({no_detections / processed_frames * 100:.1f}%)")
    print(f"{'=' * 70}\n")

    # ---- output control ----
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.output_prefix
    multi_name = args.output_multi_name or f"{prefix}_3d_positions_multi.pkl"
    single_name = args.output_single_name or f"{prefix}_3d_positions.npy"
    filtered_name = args.output_filtered_name or f"{prefix}_3d_filtered.npy"

    if args.save_multi:
        multi_path = output_dir / multi_name
        with open(multi_path, "wb") as f:
            pickle.dump(all_frames_3d, f)
        print(f"Saved multi-hand data to {multi_path}")

    if args.save_single:
        single_hand_data = []
        for frame_hands in all_frames_3d:
            if len(frame_hands) > 0:
                single_hand_data.append(frame_hands[0])
            else:
                single_hand_data.append(np.full((21, 3), np.nan))
        single_hand_array = np.array(single_hand_data)
        single_path = output_dir / single_name
        np.save(single_path, single_hand_array)
        print(f"Saved single-hand data to {single_path}")

    if args.save_filtered:
        filtered_path = output_dir / filtered_name
        np.save(filtered_path, filtered_3d[:processed_frames])
        print(f"Saved filtered 3D points to {filtered_path} (shape={filtered_3d[:processed_frames].shape})")

    print("\nTriangulation complete!")


if __name__ == "__main__":
    main()
