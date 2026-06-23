import sys, time
sys.path.insert(0, ".")

log = open("output\\tracking_verify.txt", "w", buffering=1)

def logp(msg):
    log.write(msg + "\n")
    log.flush()

import cv2
import numpy as np

video_path = "input.mp4"  # Replace with your video path

from tracknet import TrackNetWrapper
logp("Loading model...")
tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
logp("Model loaded")

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
logp(f"Video: {total} frames, {fps} fps")

positions = []
frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % 4 == 0:
        pos = tracker.predict(frame)
        positions.append((frame_idx / fps, pos))
    else:
        positions.append((frame_idx / fps, None))
    frame_idx += 1

cap.release()
logp(f"Processed {frame_idx} frames")

valid = [(t, p) for t, p in positions if p is not None]
logp(f"Valid detections: {len(valid)}")

if valid:
    xs = [p[0] for _, p in valid]
    ys = [p[1] for _, p in valid]
    logp(f"X range: [{min(xs):.3f}, {max(xs):.3f}]")
    logp(f"Y range: [{min(ys):.3f}, {max(ys):.3f}]")
    logp("First 30 valid positions:")
    for t, p in valid[:30]:
        logp(f"  t={t:.1f}s: x={p[0]:.3f}, y={p[1]:.3f}")

    # Compute per-frame velocities (pixels/s)
    logp("First 20 velocities:")
    for i in range(1, min(21, len(valid))):
        prev_t, prev_p = valid[i-1]
        cur_t, cur_p = valid[i]
        dx = cur_p[0] - prev_p[0]
        dy = cur_p[1] - prev_p[1]
        dt = cur_t - prev_t
        if dt > 0:
            speed = np.sqrt(dx**2 + dy**2) / dt
            logp(f"  t={cur_t:.1f}s: speed={speed*1000:.0f} (dx={dx*100:.1f}%, dy={dy*100:.1f}%)")

log.close()
logp("DONE")
