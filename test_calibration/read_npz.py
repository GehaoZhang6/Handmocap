import numpy as np

# 读取
data = r"C:\Users\gehao\Desktop\Projects\Handmocap\hand_Mocap-master\test_calibration\calib_out\1-2\cam1_intrinsics.npz"
# data = r"C:\Users\gehao\Desktop\Projects\Handmocap\hand_Mocap-master\test_calibration\calib_out\2-3\cam1_intrinsics.npz"
with np.load(data) as f:
    keys = f.files
    print("Keys:", keys)

    # 逐个打印 key + 数据
    for k in keys:
        v = f[k]
        print(f"\n=== {k} ===")
        if isinstance(v, np.ndarray):
            print(f"shape: {v.shape}, dtype: {v.dtype}")
            if v.size <= 50:
                print(v)
            else:
                print("head:", v.reshape(-1)[:10])  # 只打印前10个元素避免刷屏
        else:
            print(v, type(v))
