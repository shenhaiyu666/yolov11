from ultralytics import YOLO

model = YOLO(model="./model/yolo11n.pt", task='detect')
model.train(data="./datasets/helmet_test.yaml", workers=0, epochs=100, batch=16)
