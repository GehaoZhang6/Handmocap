python calibrate_K.py --video_a ./data/cal1-2/1.mp4 --video_b ./data/cal4-1/1.mp4 --out ./intrinsics1_merged.npz
python calibrate_K.py --video_a ./data/cal1-2/2.mp4 --video_b ./data/cal2-3/2.mp4 --out ./intrinsics2_merged.npz
python calibrate_K.py --video_a ./data/cal2-3/3.mp4 --video_b ./data/cal3-4/3.mp4 --out ./intrinsics3_merged.npz
python calibrate_K.py --video_a ./data/cal3-4/4.mp4 --video_b ./data/cal4-1/4.mp4 --out ./intrinsics4_merged.npz

python calibrate_two_readK.py  --video1 ./data/cal1-2/1.mp4  --video2 ./data/cal1-2/2.mp4 --intr1 ./intrinsics1_merged.npz --intr2 ./intrinsics2_merged.npz --out_dir ./calib_out/1-2
python calibrate_two_readK.py  --video1 ./data/cal2-3/2.mp4  --video2 ./data/cal2-3/3.mp4 --intr1 ./intrinsics2_merged.npz --intr2 ./intrinsics3_merged.npz --out_dir ./calib_out/2-3
python calibrate_two_readK.py  --video1 ./data/cal3-4/3.mp4  --video2 ./data/cal3-4/4.mp4 --intr1 ./intrinsics3_merged.npz --intr2 ./intrinsics4_merged.npz --out_dir ./calib_out/3-4
python calibrate_two_readK.py  --video1 ./data/cal4-1/4.mp4  --video2 ./data/cal4-1/1.mp4 --intr1 ./intrinsics4_merged.npz --intr2 ./intrinsics1_merged.npz --out_dir ./calib_out/4-1







