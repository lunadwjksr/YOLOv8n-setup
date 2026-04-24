from ultralytics import YOLO

model = YOLO("best.pt")
# This will create a folder named 'best_ncnn_model/' 
# containing 'model.param' and 'model.bin'
model.export(format="ncnn")