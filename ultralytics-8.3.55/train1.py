from ultralytics import YOLO
model_path = "ultralytics/cfg/models/11/yolo11.yaml"
data_path = "datasets/helmet_test.yaml"
if __name__ == '__main__' :
    model = YOLO(model_path)
    results = model.train(data=data_path,workers=0, epochs=100, batch=16)
