from ultralytics import YOLO
import time
import numpy as np

model = YOLO("yolo11n.engine", task="detect")

for _ in range(10):
    model(np.zeros((640, 640, 3)), verbose=False)

dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
start = time.perf_counter()
results = model(dummy_image, verbose=False)
end = time.perf_counter()
print(f"纯推理耗时: {(end - start) * 1000:.2f} ms")