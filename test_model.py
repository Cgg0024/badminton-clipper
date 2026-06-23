import sys
sys.path.insert(0, ".")

with open("output\\test_model.txt", "w") as f:
    f.write("Test 1: Import tracknet...\n")
    f.flush()
    try:
        from tracknet import TrackNetWrapper
        f.write("OK: import\n")
    except Exception as e:
        f.write(f"FAIL: {e}\n")
        sys.exit(1)

    f.write("Test 2: Load model...\n")
    f.flush()
    try:
        tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
        f.write("OK: model loaded\n")
    except Exception as e:
        f.write(f"FAIL: {e}\n")
        import traceback
        traceback.print_exc(file=f)
        sys.exit(1)

    f.write("Test 3: Test on a few frames...\n")
    f.flush()
    try:
        import cv2
        import time
        video_path = "input.mp4"  # Replace with your video path
        cap = cv2.VideoCapture(video_path)

        t0 = time.time()
        for i in range(20):
            ret, frame = cap.read()
            if not ret:
                break
            pos = tracker.predict(frame)
            if pos:
                f.write(f"Frame {i}: ball at ({pos[0]:.3f}, {pos[1]:.3f})\n")

        cap.release()
        elapsed = time.time() - t0
        f.write(f"OK: {i+1} frames in {elapsed:.1f}s ({elapsed/(i+1)*1000:.0f}ms/frame)\n")
    except Exception as e:
        f.write(f"FAIL: {e}\n")
        import traceback
        traceback.print_exc(file=f)
