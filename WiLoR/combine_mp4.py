import argparse
import cv2
import numpy as np

def _seek_to_frame(cap: cv2.VideoCapture, start: int):
    """Seek to frame index 'start' (0-based). Fallback to manual skipping if set() not reliable."""
    if start <= 0:
        return

    # Try fast seek
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
    if ok:
        # Some backends return ok=True but still not accurate; we validate by reading one frame later.
        return

    # Fallback: manual skip
    for _ in range(start):
        ok2, _ = cap.read()
        if not ok2:
            break

def side_by_side(
    left_path,
    right_path,
    out_path,
    fit="min",
    limit="min",
    startL=0,
    startR=0,
):
    """
    left 视频拼到 right 的左边，输出 out_path（无音频）
    - startL / startR: 左/右视频从第几帧开始拼接（0-based）
    - fit:
        "min": 两段缩放到共同高度=较小高度（避免放大变糊）
        "max": 两段缩放到共同高度=较大高度（会放大较小的）
    - limit:
        "min": 以较短视频为准（读到任意一边结束就停止）
        "left": 以左边时长为准（右边不够就补黑帧）
        "right": 以右边时长为准（左边不够就补黑帧）
    """
    capL = cv2.VideoCapture(left_path)
    capR = cv2.VideoCapture(right_path)
    if not capL.isOpened():
        raise RuntimeError(f"Cannot open {left_path}")
    if not capR.isOpened():
        raise RuntimeError(f"Cannot open {right_path}")

    fpsL = capL.get(cv2.CAP_PROP_FPS) or 30
    fpsR = capR.get(cv2.CAP_PROP_FPS) or 30
    fps = float(fpsL if fpsL > 0 else fpsR)

    wL = int(capL.get(cv2.CAP_PROP_FRAME_WIDTH))
    hL = int(capL.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wR = int(capR.get(cv2.CAP_PROP_FRAME_WIDTH))
    hR = int(capR.get(cv2.CAP_PROP_FRAME_HEIGHT))

    nL = int(capL.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    nR = int(capR.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    print(f"[Left ] shape(H,W)=({hL},{wL}), fps={fpsL:.3f}, frames={nL}, start={startL}")
    print(f"[Right] shape(H,W)=({hR},{wR}), fps={fpsR:.3f}, frames={nR}, start={startR}")

    # Seek to start frames
    _seek_to_frame(capL, startL)
    _seek_to_frame(capR, startR)

    if fit == "min":
        target_h = min(hL, hR)
    elif fit == "max":
        target_h = max(hL, hR)
    else:
        raise ValueError('fit must be "min" or "max"')

    def resize_to_h(frame, target_h):
        h, w = frame.shape[:2]
        if h == target_h:
            return frame
        new_w = int(round(w * (target_h / h)))
        return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)

    # 读首帧（从 start 后的第一帧开始）
    okL, frameL0 = capL.read()
    okR, frameR0 = capR.read()
    if not okL:
        raise RuntimeError(f"Left video has no frame at/after startL={startL}")
    if not okR:
        raise RuntimeError(f"Right video has no frame at/after startR={startR}")

    frameL0 = resize_to_h(frameL0, target_h)
    frameR0 = resize_to_h(frameR0, target_h)
    out_h = target_h
    out_w = frameL0.shape[1] + frameR0.shape[1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError("Cannot open VideoWriter (try another codec like 'avc1' or output .avi).")

    def black_frame(width, height):
        return np.zeros((height, width, 3), dtype=np.uint8)

    # 写第一帧
    writer.write(np.hstack([frameL0, frameR0]))

    # 为补黑准备固定宽度
    blackL = black_frame(frameL0.shape[1], out_h)
    blackR = black_frame(frameR0.shape[1], out_h)

    # 循环读写
    while True:
        okL, frameL = capL.read()
        okR, frameR = capR.read()

        if limit == "min":
            if not okL or not okR:
                break
        elif limit == "left":
            if not okL:
                break
        elif limit == "right":
            if not okR:
                break
        else:
            raise ValueError('limit must be "min" / "left" / "right"')

        if okL:
            frameL = resize_to_h(frameL, out_h)
        else:
            frameL = blackL

        if okR:
            frameR = resize_to_h(frameR, out_h)
        else:
            frameR = blackR

        writer.write(np.hstack([frameL, frameR]))

    writer.release()
    capL.release()
    capR.release()
    print(f"Saved: {out_path}")

def build_parser():
    p = argparse.ArgumentParser("Side-by-side video stitching (no audio).")
    p.add_argument("--left", required=True, help="Left video path")
    p.add_argument("--right", required=True, help="Right video path")
    p.add_argument("--out", required=True, help="Output video path")
    p.add_argument("--fit", default="min", choices=["min", "max"], help='Resize policy: "min" or "max"')
    p.add_argument("--limit", default="min", choices=["min", "left", "right"], help='Length policy: "min"/"left"/"right"')
    p.add_argument("--startL", type=int, default=0, help="Start frame for left video (0-based)")
    p.add_argument("--startR", type=int, default=0, help="Start frame for right video (0-based)")
    return p

if __name__ == "__main__":
    args = build_parser().parse_args()
    side_by_side(
        left_path=args.left,
        right_path=args.right,
        out_path=args.out,
        fit=args.fit,
        limit=args.limit,
        startL=args.startL,
        startR=args.startR,
    )
