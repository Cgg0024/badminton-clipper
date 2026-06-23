import torch, sys, traceback
sys.path.insert(0, ".")

f = open("debug_out.txt", "w", buffering=1)
f.write("step1\n"); f.flush()

from tracknet import TrackNetWrapper
f.write("step2\n"); f.flush()

tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu", predict_every=1)
f.write("step3\n"); f.flush()

import cv2
video_path = "input.mp4"  # Replace with your video path
cap = cv2.VideoCapture(video_path)
f.write(f"step4: opened={cap.isOpened()}\n"); f.flush()

for i in range(3):
    ret, frame = cap.read()
    if ret:
        pos = tracker.predict(frame)
        f.write(f"step5-{i}: pos={pos}\n"); f.flush()
    else:
        f.write(f"step5-{i}: no frame\n"); f.flush()

cap.release()
f.write("done\n")
f.close()
