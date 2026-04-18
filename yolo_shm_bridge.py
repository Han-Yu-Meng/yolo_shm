import zmq
import numpy as np
import os
import time
from multiprocessing import shared_memory
from ultralytics import YOLO
import cv2

def main():
    model_path = os.path.join(os.path.dirname(__file__), "yolo11n.engine")
    if not os.path.exists(model_path):
        print(f"TensorRT model {model_path} not found. Falling back to .pt...")
        model_path = os.path.join(os.path.dirname(__file__), "yolo11n.pt")
    
    model = YOLO(model_path, task='detect')

    shm_name = 'fins_image_shm'
    try:
        existing_shm = shared_memory.SharedMemory(name=shm_name)
    except FileNotFoundError:
        print(f"Shared memory {shm_name} not found. Waiting for C++ side to create it...")
        existing_shm = shared_memory.SharedMemory(name=shm_name, create=True, size=640*640*3)

    img_array = np.ndarray((640, 640, 3), dtype=np.uint8, buffer=existing_shm.buf)

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")

    print("YOLO Shm Bridge (ZMQ) Ready.")

    try:
        while True:
            # 等待 C++ 通知
            msg = socket.recv_string()
            if msg == "READY":
                start_time = time.perf_counter()
                
                results = model(img_array, verbose=False, imgsz=640)
                
                infer_time = time.perf_counter()
                
                res_plot = results[0].plot(labels=True, boxes=True)
                
                if res_plot.shape != (640, 640, 3):
                    res_plot = cv2.resize(res_plot, (640, 640))
                
                np.copyto(img_array, res_plot)
                
                end_time = time.perf_counter()
                
                total_ms = (end_time - start_time) * 1000
                infer_ms = (infer_time - start_time) * 1000
                
                if total_ms > 1.0: 
                    print(f"Latency: Total {total_ms:.2f}ms (Inference: {infer_ms:.2f}ms)")
                
                socket.send_string("DONE")
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        existing_shm.close()

if __name__ == "__main__":
    main()
