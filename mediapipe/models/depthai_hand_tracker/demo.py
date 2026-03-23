# demo_video.py - 视频处理示例

import cv2
from HandTracker import HandTracker
import numpy as np

def main():
    # 初始化 tracker - 读取视频文件
    tracker = HandTracker(
        input_src=r" E:\handposition\hand_Mocap-master\video\hand\0.mp4 ",  # 替换为你的视频路径
        use_lm=True, #是否启用 landmark（关键点）检测。
        solo=False,  # False=检测双手, True=只检测单手
        stats=True, #是否在控制台输出每帧的统计信息
        trace=1
    )

    # 或者使用摄像头
    # tracker = HandTracker(input_src=0)

    print("\n按 'q' 键退出\n")

    frame_count = 0

    while True:
        # 获取下一帧
        frame, hands, bag = tracker.next_frame()

        # 视频结束
        if frame is None:
            print("\n视频处理完成!")
            break

        frame_count += 1

        # 绘制检测到的手部
        for hand in hands:
            # 绘制手部关键点
            if hasattr(hand, 'landmarks'):
                # 绘制所有关键点
                for i, landmark in enumerate(hand.landmarks):
                    cv2.circle(frame, tuple(landmark), 3, (0, 255, 0), -1)

                # 绘制手部骨架连接
                connections = [
                    # 拇指
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    # 食指
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    # 中指
                    (0, 9), (9, 10), (10, 11), (11, 12),
                    # 无名指
                    (0, 13), (13, 14), (14, 15), (15, 16),
                    # 小指
                    (0, 17), (17, 18), (18, 19), (19, 20),
                    # 手掌
                    (5, 9), (9, 13), (13, 17)
                ]

                for connection in connections:
                    if connection[0] < len(hand.landmarks) and connection[1] < len(hand.landmarks):
                        pt1 = tuple(hand.landmarks[connection[0]])
                        pt2 = tuple(hand.landmarks[connection[1]])
                        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

                # 绘制边界框
                if hasattr(hand, 'rect_points'):
                    rect_points = hand.rect_points.astype(np.int32)
                    cv2.polylines(frame, [rect_points], True, (0, 0, 255), 2)

            # 显示手部标签
            if hasattr(hand, 'label'):
                label_text = f"{hand.label}"
                if hasattr(hand, 'lm_score'):
                    label_text += f" ({hand.lm_score:.2f})"

                # 在手腕位置显示标签
                if hasattr(hand, 'landmarks') and len(hand.landmarks) > 0:
                    wrist = hand.landmarks[0]
                    cv2.putText(frame, label_text, (wrist[0], wrist[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # 显示帧信息
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Hands: {len(hands)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 显示帧
        cv2.imshow("Hand Tracking", frame)

        # 按 'q' 退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n用户中断处理")
            break

    # 清理资源
    tracker.exit()
    cv2.destroyAllWindows()
    print("程序结束")


if __name__ == "__main__":
    main()