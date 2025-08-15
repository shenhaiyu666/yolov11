from PIL import Image
import cv2
from ultralytics import YOLO

# Load a pretrained YOLO11n-pose Pose model
model = YOLO(model="result/detect/train4/weights/best.pt", task='detect')

source = "data/test.jpg"

# Run inference on an image

results = model(source)  # results list
# print(results[0].boxes.xyxyn[0])
# for result in results:
# #     boxes = result.boxes  # Boxes object for bounding box outputs
# #     names = results.names #保存检测到的目标的名字列表
# #     masks = result.masks  # Masks object for segmentation masks outputs
# #     keypoints = result.keypoints  # Keypoints object for pose outputs
# #     probs = result.probs  # Probs object for classification outputs
# #     obb = result.obb  # Oriented boxes object for OBB outputs
#     result.show()  # display to screen
# #     result.save(filename="./result/result.jpg")  # save to disk 可以指定保存路径
for i, r in enumerate(results):
    # Plot results image
    im_bgr = r.plot()  # BGR-order numpy array
    im_rgb = Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image
    # Show results to screen (in supported environments)
    r.show()

    # Save results to disk
    r.save(filename=f"results{i}.jpg")
