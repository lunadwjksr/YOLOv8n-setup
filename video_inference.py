from ultralytics import YOLO

model = YOLO('best.pt')

results = model.predict(source='path/to/phto/or/video', show=True, save=True, conf=0.5)

for r in results:
    print(r.boxes)
