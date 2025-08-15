# import cv2
#
# from ultralytics import YOLO
#
# # Load the YOLO model
# yolo = YOLO('./model/best.pt',task='detect')
#
#
# # Open the video file
# video_path = "data/test.mp4"
# cap = cv2.VideoCapture(video_path)
#
# # Loop through the video frames
# while cap.isOpened():
#     # Read a frame from the video
#     success, frame = cap.read()
#
#     if success:
#         # Run YOLO inference on the frame
#         results = yolo(frame)
#
#         # Visualize the results on the frame
#         annotated_frame = results[0].plot()
#
#         # Display the annotated frame
#         cv2.imshow("YOLO Inference", annotated_frame)
#
#         # Break the loop if 'q' is pressed
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
#     else:
#         # Break the loop if the end of the video is reached
#         break
#
# # Release the video capture object and close the display window
# cap.release()
# cv2.destroyAllWindows()


import cv2
from ultralytics import YOLO

# 加载 YOLO 模型
model = YOLO('./model/best.pt', task='detect')

# 打开视频文件
video_path = "data/test.mp4"
cap = cv2.VideoCapture(video_path)

# 设置目标帧率为 30 FPS
target_fps = 30
frame_delay = int(1000 // target_fps)  # 每帧间隔毫秒数

# 控制暂停状态的变量
paused = False

print("开始播放视频。按 [空格键] 暂停/继续，按 [q] 退出。")

try:
    while cap.isOpened():
        if not paused:
            # 读取一帧
            success, frame = cap.read()
            if not success:
                print("视频播放完毕，退出。")
                break

            # 获取当前帧的时间戳（毫秒）
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            seconds = int(timestamp_ms // 1000)
            minutes = int(seconds // 60)
            seconds = int(seconds % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"

            # YOLO 推理
            results = model(frame)

            # 可视化结果
            annotated_frame = results[0].plot()

            # 在左上角添加视频时间戳
            cv2.putText(
                annotated_frame,
                f"Time: {time_str}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),  # 绿色字体
                2,
                cv2.LINE_AA
            )

            # 显示图像
            cv2.imshow("YOLO Inference", annotated_frame)

        # 检测按键
        key = cv2.waitKey(max(1, frame_delay)) & 0xFF

        if key == ord('q'):
            print("用户按下了 q 键，退出程序。")
            break
        elif key == ord(' '):
            paused = not paused
            status = "暂停" if paused else "继续"
            print(f"状态切换：{status}")
finally:
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
