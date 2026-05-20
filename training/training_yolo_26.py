
from ultralytics import YOLO
if __name__ == '__main__':
    # Load the YOLOv8 model
    model = YOLO("yolo26s.pt")
    data_yaml_path = "../data.yaml"
    # Launch training
model.train(
        data=data_yaml_path,   
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,              
        workers=0,             # 🌟 FIX: Change to 0 to prevent Windows worker timeouts           # 🌟 FIX: Tells YOLO to continue from Epoch 15
        mosaic=1.0,
        copy_paste=0.3
    )