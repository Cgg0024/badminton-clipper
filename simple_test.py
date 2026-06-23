import sys
sys.path.insert(0, ".")

import cv2
import numpy as np
from tracknet import TrackNetWrapper

video_path = "input.mp4"  # Replace with your video path

print("Loading...", flush=True)
tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
print("Loaded", flush=True)

cap = cv2.VideoCapture(video_path)

for i in range(20):
    ret, frame = cap.read()
    if not ret:
        print(f"Frame {i}: READ FAILED", flush=True)
        break
    if i % 4 == 0:
        try:
            pos = tracker.predict(frame)
            print(f"Frame {i}: predict -> {pos}", flush=True)
        except Exception as e:
            print(f"Frame {i}: ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
    else:
        print(f"Frame {i}: skip", flush=True)

cap.release()
print("DONE", flush=True)
