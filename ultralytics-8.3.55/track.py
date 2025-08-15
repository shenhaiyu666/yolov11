from ultralytics import YOLO
import cv2

yolo = YOLO('./model/best.pt', task='detect')
img = cv2.imread('data/test.jpg')
results = yolo(source=img)
for result in results:
    result.show()  # display to screen
