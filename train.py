import ultralytics
from ultralytics import YOLO

print(f"Ultralytics version{ultralytics.__version__}")

model = YOLO("yolov8n.pt")
model.train(
    data = "conf.yaml", 
    epochs=100,          
    imgsz=640,          # HIGHER resolution helps find tiny distant fires
    batch=-16,             
    mosaic=1.0,          
    mixup=0.2,           
    patience=30,         
    name = "fire_v1",    
    exist_ok = True
)