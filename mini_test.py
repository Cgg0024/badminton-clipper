import sys, time, traceback
sys.path.insert(0, ".")

log = open("output\\mini_log.txt", "w", buffering=1)

log.write("Start\n")
log.flush()

import cv2
import numpy as np

video_path = "input.mp4"  # Replace with your video path

from tracknet import TrackNetWrapper

log.write("Loading model...\n")
log.flush()
try:
    tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu", predict_every=1)
    log.write("OK\n")
    log.flush()
except Exception as e:
    log.write(f"FAIL: {e}\n{traceback.format_exc()}\n")
    log.close()
    sys.exit(1)

cap = cv2.VideoCapture(video_path)
log.write(f"Video opened: {cap.isOpened()}\n")
log.flush()

positions = []
for i in range(30):
    ret, frame = cap.read()
    if not ret:
        log.write(f"Frame {i}: READ FAIL\n")
        break
    try:
        pos = tracker.predict(frame)
        positions.append(pos)
        if i < 10 or pos is not None:
            log.write(f"Frame {i}: {pos}\n")
    except Exception as e:
        log.write(f"Frame {i}: ERROR: {e}\n{traceback.format_exc()}\n")
        break

cap.release()

valid = [p for p in positions if p is not None]
log.write(f"\nTotal: {len(positions)} frames, {len(valid)} valid\n")
if valid:
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    log.write(f"X: [{min(xs):.3f}, {max(xs):.3f}]\n")
    log.write(f"Y: [{min(ys):.3f}, {max(ys):.3f}]\n")

log.write("DONE\n")
log.close()
