import argparse
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from wilor.models import load_wilor
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset
from ultralytics import YOLO


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.0):
    """
    cam_bbox: [B,3] (s, tx, ty) in crop space (WiLoR style)
    box_center: [B,2] in full image pixels
    box_size: [B] (square bbox size in pixels)
    img_size: [B,2] (w,h)
    focal_length: scalar or [B]
    return full_cam_t: [B,3] in full image camera translation (tx,ty,tz)
    """
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
    full_cam = torch.stack([tx, ty, tz], dim=-1)
    return full_cam


def project_full_img(points_3d, cam_trans, focal_length, img_res_wh):
    """
    points_3d: (21,3) in WiLoR hand space
    cam_trans: (3,)  (tx,ty,tz)
    focal_length: scalar
    img_res_wh: (2,) (w,h)
    return: (21,2) pixel coords
    """
    if isinstance(points_3d, np.ndarray):
        pts = torch.from_numpy(points_3d).float()
    else:
        pts = points_3d.float()

    if isinstance(cam_trans, np.ndarray):
        t = torch.from_numpy(cam_trans).float()
    else:
        t = cam_trans.float()

    w = float(img_res_wh[0])
    h = float(img_res_wh[1])
    cx = w / 2.0
    cy = h / 2.0

    K = torch.eye(3, dtype=torch.float32)
    K[0, 0] = float(focal_length)
    K[1, 1] = float(focal_length)
    K[0, 2] = cx
    K[1, 2] = cy

    pts = pts + t[None, :]
    z = pts[:, 2:3].clamp(min=1e-6)
    pts_norm = pts / z
    pts_2d_h = (K @ pts_norm.T).T
    pts_2d = pts_2d_h[:, :2]
    return pts_2d.cpu().numpy()


def list_images(folder: Path, patterns: List[str]) -> List[Path]:
    imgs: List[Path] = []
    for pat in patterns:
        imgs.extend(folder.glob(pat))
    return sorted(imgs)


def detect_and_wilor_2d(
    img_bgr: np.ndarray,
    detector: YOLO,
    model,
    model_cfg,
    device: torch.device,
    rescale_factor: float,
    conf_thr: float,
    max_hands: int,
    only_right: bool,
) -> List[Tuple[np.ndarray, None, str, float]]:
    """
    Return a list of detections compatible with your triangulation script:
      det = (pts_21x2, None, "Unknown", conf)

    only_right=True: only keep hands with batch['right'][n] == 1
    """
    results = detector(img_bgr, conf=conf_thr, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return []

    # boxes.data: [x1,y1,x2,y2,conf,cls]
    boxes_data = results.boxes.data.detach().cpu().numpy().astype(np.float32)

    # sort by bbox conf, then keep top max_hands
    boxes_data = boxes_data[np.argsort(-boxes_data[:, 4])]
    boxes_data = boxes_data[:max_hands]

    bboxes = boxes_data[:, :4].astype(np.float32)
    bbox_confs = boxes_data[:, 4].astype(np.float32)
    right = boxes_data[:, 5].astype(np.float32)  # cls: 0/1 (your detector.pt)

    dataset = ViTDetDataset(model_cfg, img_bgr, bboxes, right, rescale_factor=rescale_factor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    dets_out: List[Tuple[np.ndarray, None, str, float]] = []
    conf_ptr = 0

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        multiplier = (2 * batch["right"] - 1)
        pred_cam = out["pred_cam"].clone()
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]

        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()  # [B,2] (w,h)

        scaled_focal_length = (
            model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        )
        # scaled_focal_length
        focal_scalar = float(scaled_focal_length.detach().cpu().item())

        pred_cam_t_full = cam_crop_to_full(
            pred_cam, box_center, box_size, img_size, scaled_focal_length
        ).detach().cpu().numpy()  # [B,3]

        B = batch["img"].shape[0]
        for n in range(B):
            # ✅ use batch['right'][n] to decide keep/discard
            is_right = float(batch["right"][n].detach().cpu().numpy())

            # advance conf pointer regardless (keep alignment with bbox_confs order)
            conf_val = float(bbox_confs[min(conf_ptr, len(bbox_confs) - 1)])
            conf_ptr += 1

            if only_right and is_right < 0.5:
                continue

            joints_hand = out["pred_keypoints_3d"][n].detach().cpu().numpy().astype(np.float32)  # (21,3)

            # mirror fix (same as your original)
            joints_hand[:, 0] = (2 * is_right - 1) * joints_hand[:, 0]

            cam_t = pred_cam_t_full[n].astype(np.float32)
            img_wh = img_size[n].detach().cpu().numpy().astype(np.float32)  # (w,h)

            joints_2d_full = project_full_img(
                joints_hand, cam_t, focal_scalar, img_wh
            ).astype(np.float32)

            dets_out.append((joints_2d_full, None, "Unknown", conf_val))

    return dets_out[:max_hands]


def main():
    parser = argparse.ArgumentParser(
        description="Run WiLoR per-image and save 2D keypoints into triangulation-compatible PKL."
    )
    parser.add_argument(
        "--img_root",
        type=str,
        required=True,
        help="Either a folder of images (single-cam), or a folder containing *_frames subfolders (multi-cam).",
    )
    parser.add_argument("--out_pkl", type=str, required=True, help="Output detections PKL path.")
    parser.add_argument("--patterns", nargs="+", default=["*.jpg", "*.png", "*.jpeg"], help="Image patterns")
    parser.add_argument("--rescale_factor", type=float, default=2.0)
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO conf threshold")
    parser.add_argument("--max-hands-per-view", type=int, default=1)
    parser.add_argument("--device", type=str, default='cuda', help="cuda / cpu, default auto")
    parser.add_argument("--sequence", type=str, default="hand", help="sequence name stored in pkl")

    # ✅ NEW
    parser.add_argument("--only-right", action="store_true", help="Only keep right hands (batch['right']==1).")

    args = parser.parse_args()

    img_root = Path(args.img_root)
    out_pkl = Path(args.out_pkl)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)

    # device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # load models
    model, model_cfg = load_wilor(
        checkpoint_path="./pretrained_models/wilor_final.ckpt",
        cfg_path="./pretrained_models/model_config.yaml",
    )
    detector = YOLO("./pretrained_models/detector.pt")

    model = model.to(device).eval()
    detector = detector.to(device)

    # multi-cam: folders like "*_frames"
    cam_dirs = sorted([p for p in img_root.iterdir() if p.is_dir() and p.name.lower().endswith("_frames")])
    multi_cam = len(cam_dirs) >= 2

    if multi_cam:
        cam_image_lists = [list_images(cd, args.patterns) for cd in cam_dirs]
        min_len = min(len(lst) for lst in cam_image_lists)
        if min_len == 0:
            raise RuntimeError(f"Found cam dirs but no images under: {img_root}")

        cam_image_lists = [lst[:min_len] for lst in cam_image_lists]
        num_cams = len(cam_dirs)
        frame_count = min_len

        detections = []
        print(f"[Mode] Multi-cam: {num_cams} cams, {frame_count} frames (aligned by sorted filenames)")
        print(f"[Filter] only_right={bool(args.only_right)}")

        for fi in tqdm(range(frame_count), desc="Frames"):
            frame_cams = []
            for ci in range(num_cams):
                img_path = cam_image_lists[ci][fi]
                img = cv2.imread(str(img_path))
                if img is None:
                    frame_cams.append([])
                    continue
                dets = detect_and_wilor_2d(
                    img,
                    detector,
                    model,
                    model_cfg,
                    device,
                    rescale_factor=args.rescale_factor,
                    conf_thr=args.conf,
                    max_hands=args.max_hands_per_view,
                    only_right=args.only_right,
                )
                frame_cams.append(dets)
            detections.append(frame_cams)

        # placeholder (triangulation can override via --video-dir)
        video_paths = [str(p) for p in cam_dirs]

    else:
        img_paths = list_images(img_root, args.patterns)
        if len(img_paths) == 0:
            raise RuntimeError(f"No images found in: {img_root}")

        num_cams = 1
        frame_count = len(img_paths)
        detections = []

        print(f"[Mode] Single-cam: {frame_count} frames (1 cam)")
        print(f"[Filter] only_right={bool(args.only_right)}")

        for img_path in tqdm(img_paths, desc="Images"):
            img = cv2.imread(str(img_path))
            if img is None:
                detections.append([[]])
                continue

            dets = detect_and_wilor_2d(
                img,
                detector,
                model,
                model_cfg,
                device,
                rescale_factor=args.rescale_factor,
                conf_thr=args.conf,
                max_hands=args.max_hands_per_view,
                only_right=args.only_right,
            )
            detections.append([dets])

        video_paths = [str(img_root)]

    payload = {
        "version": 1,
        "sequence": args.sequence,
        "video_paths": video_paths,
        "frame_count": frame_count,
        "num_cams": num_cams,
        "frames_requested": None,
        "det_config": "wilor+yolo(detector.pt)",
        "det_checkpoint": "./pretrained_models/detector.pt",
        "pose_config": "wilor(model_config.yaml)",
        "pose_checkpoint": "./pretrained_models/wilor_final.ckpt",
        "det_score_thr": float(args.conf),
        "pose_score_thr": 0.0,
        "max_hands_per_view": int(args.max_hands_per_view),
        "detections": detections,
    }

    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f)

    print(f"[OK] Saved triangulation-compatible detections pkl: {out_pkl}")
    print(f"     num_cams={num_cams}, frame_count={frame_count}, max_hands_per_view={args.max_hands_per_view}")
    if num_cams < 2:
        print("[Warn] num_cams < 2: triangulation will not produce 3D (needs >=2 cameras).")


if __name__ == "__main__":
    main()
