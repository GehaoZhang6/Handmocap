python rename_files.py --video-dir ./data/0113_4updown/video_0113_4updown/hand1 --dry-run
python video2img.py --video-root ./data/0113_4updown/video_0113_4updown/hand2 --start 30
python clip_video.py --video-dir ./data/0113_4updown/video_0113_4updown/hand2 --start 30

python calibration.py --video_dir ./data/0106_4up/video_0106_4up/camera --output_dir ./data/0106_4up/output_0106_4up/calibration
python demo.py --img_root ./data/0113_4updown/video_0113_4updown/hand2 --out_pkl ./data/0113_4updown/output_0113_4updown/hand2/detections/hand2_wilor_2d.pkl --max-hands-per-view 1 --conf 0.3 --only-right
python hand_filtered_triangulation.py --output-multi-name hand2_3d_multi.pkl --detections ./data/0113_4updown/output_0113_4updown/hand2/detections/hand2_wilor_2d.pkl --calib-file ./data/0113_4updown/output_0113_4updown/calibration/multi_camera_calib.npz --output-dir ./data/0113_4updown/output_0113_4updown/hand2/tracking --output-prefix hand2 --no-save-single --display --video-dir ./data/0113_4updown/video_0113_4updown/hand2
python plot_reproj_collage.py --detections-2d ./data/0113_4updown/output_0113_4updown/hand2/detections/hand2_wilor_2d.pkl --triangulated-3d ./data/0113_4updown/output_0113_4updown/hand2/tracking/hand2_3d_multi.pkl --calib-file ./data/0113_4updown/output_0113_4updown/calibration/multi_camera_calib.npz --video-dir ./data/0113_4updown/video_0113_4updown/hand2 --out ./data/0113_4updown/output_0113_4updown/hand2/evaluation/hand2_reproj_collage.mp4 --preview
python filter3d_and_plot_3d.py --in ./data/0113_4updown/output_0113_4updown/hand2/tracking/hand2_3d_multi.pkl --out-video ./data/0113_4updown/output_0113_4updown/hand2/evaluation/hand2_hand3d.mp4 --fps 30 --show-stats --camera-view --calib-file ./data/0113_4updown/output_0113_4updown/calibration/multi_camera_calib.npz --view-cam 5
python combine_mp4.py --left  ./data/0113_4updown/output_0113_4updown/hand2/evaluation/hand2_hand3d.mp4 --right ./data/0113_4updown/output_0113_4updown/hand2/evaluation/hand2_reproj_collage.mp4 --out  ./data/0113_4updown/output_0113_4updown/hand2/evaluation/combined.mp4 --startL 0 --startR 0



