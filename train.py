from ultralytics import YOLO

model = YOLO("yolov11n")  # load last checkpoint
results = model.train(data="data.yaml", epochs=200, imgsz=640, device=0)
