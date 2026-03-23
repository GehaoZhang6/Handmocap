#!/usr/bin/env bash
set -euo pipefail

# 你想用哪个 python，就改这里（例如 conda env: python）
PY=python

#calibration.py camera的数量由文件夹内的MP4文件数量决定
# SCRIPTS=(
#   "calibration.py --video_dir ./video/camera --output_dir ./output/calibration"
#   "hand_inference_depthai.py --video-dir ./video/cup --output-dir ./output/detections --output-name cup_det.pkl"
#   "filter2d.py --filtered-name cup_smooth.pkl --detections ./output/detections/cup_det.pkl --video-dir ./video/cup --filtered-dir ./output/detections"
#   "hand_filtered_triangulation.py --output-multi-name cup_3d_multi.pkl --detections ./output/detections/cup_smooth.pkl --calib-file ./output/calibration/multi_camera_calib.npz --output-dir ./output/tracking --output-prefix cup --no-save-single --display --video-dir ./video/cup"
#   "plot_reproj_collage.py --detections-2d ./output/detections/cup_smooth.pkl --triangulated-3d ./output/tracking/cup_3d_multi.pkl --calib-file ./output/calibration/multi_camera_calib.npz --video-dir ./video/cup --out ./output/evaluation/cup_reproj_collage.mp4 --preview"
# )
python filter3d_and_plot_3d.py --in output/tracking/hand_3d_positions.npy --out-video output/evaluation/hand3d.mp4 --fps 30 --show-stats

SCRIPTS=(
  "hand_inference_depthai.py --video-dir ./video/cup --output-dir ./output/detections --output-name cup_det.pkl"
  "hand_filtered_triangulation.py --output-multi-name cup_3d_multi.pkl --detections ./output/detections/cup_det.pkl --calib-file ./output/calibration/multi_camera_calib.npz --output-dir ./output/tracking --output-prefix cup --no-save-single --display --video-dir ./video/cup"
  "plot_reproj_collage.py --detections-2d ./output/detections/cup_det.pkl --triangulated-3d ./output/tracking/cup_3d_multi.pkl --calib-file ./output/calibration/multi_camera_calib.npz --video-dir ./video/cup --out ./output/evaluation/cup_reproj_collage_no_filter2d.mp4 --preview"
)
mkdir -p logs

ts() { date +"%Y-%m-%d_%H-%M-%S"; }

echo "[run_all] Using: $($PY -V)"
echo "[run_all] Start: $(date)"

for s in "${SCRIPTS[@]}"; do
  if [[ ! -f "$s" ]]; then
    echo "[run_all][ERROR] Missing file: $s"
    exit 1
  fi

  LOG="logs/$(basename "$s" .py)_$(ts).log"
  echo -e "\n[run_all] Running: $s  ->  $LOG"
  # 让 stdout+stderr 同时写入日志，并保留到终端
  $PY -u "$s" 2>&1 | tee "$LOG"
done

echo -e "\n[run_all] Done: $(date)"
