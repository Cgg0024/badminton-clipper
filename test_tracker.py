import sys, time
sys.path.insert(0, ".")

print("Importing...", flush=True)
import cv2
import numpy as np

video_path = "input.mp4"  # Replace with your video path

cap = cv2.VideoCapture(video_path)
print(f"Opened: {cap.isOpened()}", flush=True)

print("Loading 3 frames...", flush=True)
frames = []
for i in range(3):
    ret, frame = cap.read()
    if ret:
        frames.append(frame)
        print(f"  Frame {i}: {frame.shape}", flush=True)
    else:
        print(f"  Frame {i}: FAIL", flush=True)
cap.release()

print("Loading tracker...", flush=True)
from tracknet import TrackNetWrapper
tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
print("Tracker ready", flush=True)

print("Testing predict on 3 frames...", flush=True)
for i, frame in enumerate(frames):
    t0 = time.time()
    pos = tracker.predict(frame)
    elapsed = time.time() - t0
    print(f"  Frame {i}: pos={pos}, time={elapsed:.2f}s", flush=True)

print("Testing a 4th frame...", flush=True)
ret, frame = cap.open(video_path) and False
# Can't reopen, just use first frame again
pos = tracker.predict(frames[0])
print(f"  4th predict: pos={pos}", flush=True)

print("ALL DONE", flush=True)
