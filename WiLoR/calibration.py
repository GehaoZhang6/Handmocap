import argparse
import cv2
import math
import numpy as np
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from video_utils import discover_sequence_videos


def parse_args():
    parser = argparse.ArgumentParser("Multi-camera calibration from chessboard videos")

    # ============== IO ==============
    parser.add_argument(
        "--base_dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Project root. Default = directory of this script. "
             "If --video_dir not set, videos assumed under <base_dir>/video/<sequence>/",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default="camera",
        help="Calibration sequence folder name under <base_dir>/video/<sequence>/",
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default="",
        help="Override input video folder. If set, ignore <base_dir>/video/<sequence>/ discovery.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Override output folder. Default = <base_dir>/output/calibration/",
    )
    parser.add_argument(
        "--calib_name",
        type=str,
        default="multi_camera_calib.npz",
        help="Output filename for calibration params npz",
    )
    parser.add_argument(
        "--rectify_name",
        type=str,
        default="multi_camera_rectify.npz",
        help="Output filename for rectification params npz",
    )

    # ============== sampling ==============
    parser.add_argument("--sample_every_n_frames", type=int, default=1,
                        help="Extract every Nth frame for detection")
    parser.add_argument("--max_frames", type=int, default=50,
                        help="Max number of valid multi-view chessboard sets to collect")

    # ============== chessboard ==============
    parser.add_argument("--chessboard_cols", type=int, default=9,
                        help="Number of inner corners per row (columns)")
    parser.add_argument("--chessboard_rows", type=int, default=6,
                        help="Number of inner corners per column (rows)")
    parser.add_argument("--square_size", type=float, default=0.023,
                        help="Meters per square")

    return parser.parse_args()


def _stack_preview_grid(frames: List[np.ndarray]) -> Optional[np.ndarray]:
    if not frames:
        return None

    rows = int(math.ceil(math.sqrt(len(frames))))
    cols = int(math.ceil(len(frames) / rows))

    h, w = frames[0].shape[:2]
    grid = np.zeros((rows * h, cols * w, 3), dtype=frames[0].dtype)

    for idx, frame in enumerate(frames):
        r = idx // cols
        c = idx % cols
        target = grid[r * h: (r + 1) * h, c * w: (c + 1) * w]
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        target[:] = frame
    return grid


# =====================================================
# 3b. HELPER UTILITIES FOR BUNDLE ADJUSTMENT
# =====================================================
def _vec_to_rot(vec: np.ndarray) -> np.ndarray:
    """Convert axis-angle vector to rotation matrix."""
    R, _ = cv2.Rodrigues(vec.reshape(3, 1))
    return R


def _rot_to_vec(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to axis-angle vector."""
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3)


def _finite_difference_jacobian(
    x: np.ndarray,
    func: Callable[[np.ndarray], np.ndarray],
    fx: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Numerical Jacobian via forward finite differences."""
    if fx is None:
        fx = func(x)
    J = np.zeros((fx.size, x.size), dtype=np.float64)
    for idx in range(x.size):
        x_step = x.copy()
        x_step[idx] += eps
        fx_step = func(x_step)
        J[:, idx] = (fx_step - fx) / eps
    return J


def _levenberg_marquardt(
    x0: np.ndarray,
    residual_func: Callable[[np.ndarray], np.ndarray],
    max_iter: int = 10,
    damping: float = 1e-3,
    grad_tol: float = 1e-6,
    step_tol: float = 1e-6,
) -> np.ndarray:
    """Small-scale Levenberg–Marquardt with numerical Jacobian."""
    x = x0.astype(np.float64, copy=True)
    lam = damping

    for _ in range(max_iter):
        fx = residual_func(x)
        J = _finite_difference_jacobian(x, residual_func, fx)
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

        x_candidate = x + delta
        fx_candidate = residual_func(x_candidate)

        if np.linalg.norm(fx_candidate) < np.linalg.norm(fx):
            x = x_candidate
            lam = max(lam * 0.5, 1e-6)
        else:
            lam *= 2.0

    return x


def _project_board_points(
    objp: np.ndarray,
    board_param: np.ndarray,
    cam_param: Optional[np.ndarray],
    K_cam: np.ndarray,
    D_cam: np.ndarray,
) -> np.ndarray:
    """Project board points for a single camera."""
    rvec_board = board_param[:3]
    tvec_board = board_param[3:].reshape(3, 1)

    if cam_param is None:
        rvec_cam = np.zeros(3, dtype=np.float64)
        tvec_cam = np.zeros((3, 1), dtype=np.float64)
    else:
        rvec_cam = cam_param[:3]
        tvec_cam = cam_param[3:].reshape(3, 1)

    R_cam = _vec_to_rot(rvec_cam)
    t_cam = tvec_cam

    R_board = _vec_to_rot(rvec_board)
    t_board = tvec_board

    R_comp = R_cam @ R_board
    t_comp = R_cam @ t_board + t_cam

    rvec_comp = _rot_to_vec(R_comp)
    proj, _ = cv2.projectPoints(objp, rvec_comp, t_comp, K_cam, D_cam)
    return proj.reshape(-1, 2)


def _board_residual(
    params: np.ndarray,
    objp: np.ndarray,
    observations: List[np.ndarray],
    cam_params: List[Optional[np.ndarray]],
    K_list: List[np.ndarray],
    D_list: List[np.ndarray],
) -> np.ndarray:
    residuals = []
    for cam_idx, obs in enumerate(observations):
        if obs is None:
            continue
        proj = _project_board_points(objp, params, cam_params[cam_idx], K_list[cam_idx], D_list[cam_idx])
        residuals.append((proj - obs.reshape(-1, 2)).reshape(-1))
    return np.concatenate(residuals)


def _camera_residual(
    params: np.ndarray,
    objpoints: List[np.ndarray],
    board_params: List[np.ndarray],
    observations: List[Optional[np.ndarray]],
    K_cam: np.ndarray,
    D_cam: np.ndarray,
) -> np.ndarray:
    residuals = []
    for objp, obs, board_param in zip(objpoints, observations, board_params):
        if obs is None:
            continue
        proj = _project_board_points(objp, board_param, params, K_cam, D_cam)
        residuals.append((proj - obs.reshape(-1, 2)).reshape(-1))
    return np.concatenate(residuals)


def bundle_adjust_extrinsics(
    objpoints: List[np.ndarray],
    imgpoints: List[List[np.ndarray]],
    K_list: List[np.ndarray],
    D_list: List[np.ndarray],
    initial_R: List[np.ndarray],
    initial_T: List[np.ndarray],
    outer_iters: int = 4,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Alternating bundle adjustment refining board poses and camera extrinsics."""
    num_cams = len(K_list)
    num_sets = len(objpoints)

    # Initial board poses from camera 0 using PnP
    board_params: List[np.ndarray] = []
    for set_idx in range(num_sets):
        objp = objpoints[set_idx]
        obs = imgpoints[0][set_idx].reshape(-1, 2)
        success, rvec, tvec = cv2.solvePnP(
            objp, obs, K_list[0], D_list[0], flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            raise RuntimeError(f"solvePnP failed for set {set_idx}")
        if hasattr(cv2, "solvePnPRefineLM"):
            rvec, tvec = cv2.solvePnPRefineLM(objp, obs, K_list[0], D_list[0], rvec, tvec)
        board_params.append(np.hstack([rvec.reshape(3), tvec.reshape(3)]))

    # Camera parameters (cam 0 fixed)
    cam_params: List[Optional[np.ndarray]] = [None]
    for cam_idx in range(1, num_cams):
        rvec = _rot_to_vec(initial_R[cam_idx])
        tvec = initial_T[cam_idx].reshape(3)
        cam_params.append(np.hstack([rvec, tvec]))

    for _ in range(outer_iters):
        # Update board poses
        for set_idx in range(num_sets):
            observations = [
                imgpoints[cam_idx][set_idx] if len(imgpoints[cam_idx]) > set_idx else None
                for cam_idx in range(num_cams)
            ]
            residual = lambda params: _board_residual(
                params, objpoints[set_idx], observations, cam_params, K_list, D_list
            )
            board_params[set_idx] = _levenberg_marquardt(
                board_params[set_idx], residual, max_iter=10
            )

        # Update each camera extrinsic (cam 0 remains fixed)
        for cam_idx in range(1, num_cams):
            observations = imgpoints[cam_idx]
            residual = lambda params, cam_idx=cam_idx: _camera_residual(
                params,
                objpoints,
                board_params,
                observations,
                K_list[cam_idx],
                D_list[cam_idx],
            )
            cam_params[cam_idx] = _levenberg_marquardt(
                cam_params[cam_idx], residual, max_iter=12
            )

    # Convert optimized parameters back to matrices/vectors
    refined_R = [np.eye(3, dtype=np.float64) for _ in range(num_cams)]
    refined_T = [np.zeros((3, 1), dtype=np.float64) for _ in range(num_cams)]
    refined_board = []

    for cam_idx in range(num_cams):
        if cam_idx == 0:
            refined_R[cam_idx] = np.eye(3, dtype=np.float64)
            refined_T[cam_idx] = np.zeros((3, 1), dtype=np.float64)
        else:
            param = cam_params[cam_idx]
            refined_R[cam_idx] = _vec_to_rot(param[:3])
            refined_T[cam_idx] = param[3:].reshape(3, 1)

    for board_param in board_params:
        refined_board.append(board_param.copy())

    return refined_R, refined_T, refined_board


def main():
    args = parse_args()

    # =====================================================
    # 1. SETTINGS (CLI)
    # =====================================================
    BASE_DIR = Path(args.base_dir).expanduser().resolve()
    CALIB_SEQUENCE = args.sequence

    # Input videos
    if args.video_dir:
        video_dir = Path(args.video_dir).expanduser().resolve()
        exts = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
        camera_videos = sorted([str(p) for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        if len(camera_videos) == 0:
            raise RuntimeError(f"No videos found in --video_dir: {video_dir}")
        print(f"Using --video_dir: {video_dir}")
    else:
        camera_videos = [str(p) for p in discover_sequence_videos(BASE_DIR, CALIB_SEQUENCE)]
        if len(camera_videos) == 0:
            raise RuntimeError(
                f"No calibration videos found under {BASE_DIR / 'video' / CALIB_SEQUENCE}. "
                f"Try --video_dir to override."
            )

    num_cams = len(camera_videos)
    print(f"Discovered {num_cams} calibration video(s).")

    # Frame sampling settings
    sample_every_n_frames = args.sample_every_n_frames
    max_frames = args.max_frames

    # Chessboard parameters
    chessboard_size = (args.chessboard_cols, args.chessboard_rows)
    square_size = args.square_size

    # Termination criteria for corner refinement
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

    # =====================================================
    # 2. PREPARE OBJECT POINTS (3D reference grid)
    # =====================================================
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size

    # =====================================================
    # 3. LOAD VIDEOS AND FIND CORNERS
    # =====================================================
    print("Opening video captures...")
    caps = []
    for i, video_path in enumerate(camera_videos):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open camera {i} video: {video_path}")
            raise RuntimeError(f"Could not open video: {video_path}")
        caps.append(cap)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Camera {i}: {fps:.2f} fps, {frames} frames | {video_path}")

    print(f"\nSampling every {sample_every_n_frames} frames, max {max_frames} sets\n")

    cv2.namedWindow("Calibration preview", cv2.WINDOW_NORMAL)

    # Arrays to store object points and image points for each camera
    objpoints = []  # 3D points in real world (shared across all cameras)
    imgpoints = [[] for _ in range(num_cams)]  # 2D points for each camera

    frame_count = 0
    sets_collected = 0
    img_shape = None

    while sets_collected < max_frames:
        # Read frames from all cameras
        frames = []
        all_valid = True

        for cap in caps:
            ret, frame = cap.read()
            if not ret:
                all_valid = False
                break
            frames.append(frame)

        if not all_valid:
            print("Reached end of video(s)")
            break

        # Only process every Nth frame
        if frame_count % sample_every_n_frames != 0:
            frame_count += 1
            continue

        # Convert to grayscale
        grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]

        # Store image shape
        if img_shape is None:
            img_shape = grays[0].shape[::-1]

        # Find chessboard corners in all cameras
        corners_list = []
        all_found = True

        for i, gray in enumerate(grays):
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
            if ret:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                corners_list.append(corners)
            else:
                all_found = False
                break

        display_frames = [frame.copy() for frame in frames]

        if all_found:
            # Add to calibration data
            objpoints.append(objp)
            for i, corners in enumerate(corners_list):
                imgpoints[i].append(corners)

            sets_collected += 1

            for i, (frame_disp, corners) in enumerate(zip(display_frames, corners_list)):
                cv2.drawChessboardCorners(frame_disp, chessboard_size, corners, True)
                cv2.putText(
                    frame_disp,
                    f"Cam {i} | Set {sets_collected}/{max_frames}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            print(f"Frame {frame_count}: Collected set {sets_collected}/{max_frames}")
        else:
            for i, frame_disp in enumerate(display_frames):
                cv2.putText(
                    frame_disp,
                    f"Cam {i} | Searching",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2,
                )

        preview = _stack_preview_grid(display_frames)
        if preview is not None:
            cv2.imshow("Calibration preview", preview)
            cv2.waitKey(1)
        else:
            # Report which cameras didn't detect
            missing = [str(i) for i, (ret, _) in enumerate(
                [cv2.findChessboardCorners(gray, chessboard_size, None) for gray in grays]
            ) if not ret]
            print(f"Frame {frame_count}: Chessboard not detected in cameras: {', '.join(missing)}")

        frame_count += 1

    # Release resources
    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()

    if sets_collected == 0:
        raise RuntimeError("No valid calibration sets found!")

    print(f"\nCollected {sets_collected} valid calibration sets")

    # =====================================================
    # 4. CALIBRATE INDIVIDUAL CAMERAS
    # =====================================================
    print("\nCalibrating individual cameras...")
    K_list = []  # Intrinsic matrices
    D_list = []  # Distortion coefficients

    for i in range(num_cams):
        ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints[i], img_shape, None, None
        )
        K_list.append(K)
        D_list.append(D)
        print(f"Camera {i} calibration error: {ret:.4f}")

    # =====================================================
    # 5. PAIRWISE STEREO CALIBRATION
    # =====================================================
    print("\nPerforming pairwise stereo calibrations...")

    R_list = [np.eye(3)]               # Camera 0 ref
    T_list = [np.zeros((3, 1))]        # Camera 0 at origin
    E_list = []
    F_list = []

    flags = cv2.CALIB_FIX_INTRINSIC

    for cam_idx in range(1, num_cams):
        print(f"\nStereo calibration: Camera 0 <-> Camera {cam_idx}")

        retval, K0, D0, K_cam, D_cam, R, T, E, F = cv2.stereoCalibrate(
            objpoints, imgpoints[0], imgpoints[cam_idx],
            K_list[0], D_list[0], K_list[cam_idx], D_list[cam_idx],
            img_shape,
            criteria=criteria,
            flags=flags
        )

        R_list.append(R)
        T_list.append(T)
        E_list.append(E)
        F_list.append(F)

        print(f"  RMS error: {retval:.4f}")
        print(f"  Translation (meters): {T.T[0]}")
        baseline = np.linalg.norm(T)
        print(f"  Baseline: {baseline * 1000:.2f} mm")

    # =====================================================
    # 5b. GLOBAL BUNDLE ADJUSTMENT REFINEMENT
    # =====================================================
    print("\nRefining extrinsics with bundle adjustment...")
    refined_R, refined_T, refined_board_params = bundle_adjust_extrinsics(
        objpoints,
        imgpoints,
        K_list,
        D_list,
        R_list,
        T_list,
        outer_iters=4,
    )

    R_list = refined_R
    T_list = refined_T
    print("Bundle adjustment refinement complete.")

    # =====================================================
    # 6. SAVE PARAMETERS
    # =====================================================
    print("\nSaving calibration parameters...")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = BASE_DIR / "output" / "calibration"
    os.makedirs(output_dir, exist_ok=True)

    calib_payload = {"num_cams": num_cams}
    for idx in range(num_cams):
        calib_payload[f"K{idx}"] = K_list[idx]
        calib_payload[f"D{idx}"] = D_list[idx]
        if idx > 0:
            calib_payload[f"R{idx}"] = R_list[idx]
            calib_payload[f"T{idx}"] = T_list[idx]

    for idx, (E, F) in enumerate(zip(E_list, F_list), start=1):
        calib_payload[f"E{idx}"] = E
        calib_payload[f"F{idx}"] = F

    calib_path = output_dir / args.calib_name
    np.savez(calib_path, **calib_payload)
    print(f"Saved multi-camera calibration to '{calib_path}'")

    # =====================================================
    # 7. COMPUTE RECTIFICATION FOR KEY PAIRS
    # =====================================================
    print("\nComputing rectification for camera pairs...")

    rectify_data = {}
    for cam_idx in range(1, num_cams):
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K_list[0],
            D_list[0],
            K_list[cam_idx],
            D_list[cam_idx],
            img_shape,
            R_list[cam_idx],
            T_list[cam_idx],
            alpha=0,
        )

        rectify_data[f"R1_0{cam_idx}"] = R1
        rectify_data[f"R2_0{cam_idx}"] = R2
        rectify_data[f"P1_0{cam_idx}"] = P1
        rectify_data[f"P2_0{cam_idx}"] = P2
        rectify_data[f"Q_0{cam_idx}"] = Q

        print(f"  Camera 0-{cam_idx}: Rectification computed")

    rectify_path = output_dir / args.rectify_name
    if rectify_data:
        np.savez(rectify_path, **rectify_data)
        print(f"\nSaved rectification parameters to '{rectify_path}'")
    else:
        print("\nSkipping rectification export (requires at least two cameras).")

    # =====================================================
    # 8. SUMMARY
    # =====================================================
    print("\n" + "=" * 70)
    print(f"{num_cams}-CAMERA CALIBRATION COMPLETE")
    print("=" * 70)
    print(f"Processed {sets_collected} calibration frames")
    print(f"Image size: {img_shape}")
    print(f"\nCamera configuration (relative to Camera 0):")
    print(f"  Camera 0: [Reference] (0, 0, 0)")
    for i in range(1, num_cams):
        T = T_list[i].flatten()
        print(f"  Camera {i}: ({T[0]:.3f}, {T[1]:.3f}, {T[2]:.3f}) meters")
    print("=" * 70)


if __name__ == "__main__":
    main()
