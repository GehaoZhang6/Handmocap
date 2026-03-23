import os

# ===== 改成你的视频所在目录 =====
VIDEO_DIR = r"./video_0106_4up/hand1"

# 支持的视频格式
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# 读取视频文件
videos = []
for f in os.listdir(VIDEO_DIR):
    ext = os.path.splitext(f)[1].lower()
    if ext in VIDEO_EXTS:
        full_path = os.path.join(VIDEO_DIR, f)
        # Windows 下 getctime 是创建时间
        t = os.path.getctime(full_path)
        # print(t)
        videos.append((f, full_path, t))

# 按时间排序（从早到晚）
videos.sort(key=lambda x: x[2])

# 顺序重命名
for i, (name, old_path, _) in enumerate(videos, start=1):
    new_name = f"{i}.mp4"
    new_path = os.path.join(VIDEO_DIR, new_name)

    if os.path.exists(new_path):
        print(f"跳过，已存在：{new_name}")
        continue

    os.rename(old_path, new_path)
    print(f"{name}  ->  {new_name}")

print("\n✅ 重命名完成")
