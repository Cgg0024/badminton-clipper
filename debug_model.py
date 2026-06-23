import sys, time

with open("output\\debug.txt", "w") as f:
    f.write("Step 1: cv2 import...\n")
    f.flush()
    try:
        import cv2
        f.write("OK\n")
    except Exception as e:
        f.write(f"FAIL: {e}\n")
        sys.exit(1)

    video_path = "input.mp4"  # Replace with your video path

    f.write("Step 2: VideoCapture...\n")
    f.flush()
    cap = cv2.VideoCapture(video_path)
    f.write(f"OK: opened={cap.isOpened()}\n")
    f.flush()

    f.write("Step 3: Read 1 frame...\n")
    f.flush()
    ret, frame = cap.read()
    f.write(f"OK: ret={ret}, shape={frame.shape if ret else 'None'}\n")
    f.flush()

    f.write("Step 4: cvtColor + resize...\n")
    f.flush()
    import numpy as np
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (288, 288))
    img = img.astype(np.float32) / 255.0
    f.write(f"OK: shape={img.shape}, range=[{img.min():.2f}, {img.max():.2f}]\n")
    f.flush()

    f.write("Step 5: Import torch...\n")
    f.flush()
    import torch
    f.write("OK\n")
    f.flush()

    f.write("Step 6: to_tensor...\n")
    f.flush()
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    f.write(f"OK: shape={tensor.shape}\n")
    f.flush()

    f.write("Step 7: Load model...\n")
    f.flush()
    sys.path.insert(0, ".")
    from tracknet import TrackNetV3
    model = TrackNetV3(in_channels=9)
    state = torch.load("tracknetv3.pt", map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    f.write("OK\n")
    f.flush()

    f.write("Step 8: Need 3 frames (9 channels). Stack 3 copies of same frame...\n")
    f.flush()
    stacked = np.concatenate([img, img, img], axis=2)
    tensor = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0)
    f.write(f"OK: shape={tensor.shape}\n")
    f.flush()

    f.write("Step 9: Forward pass...\n")
    f.flush()
    t0 = time.time()
    with torch.no_grad():
        heatmap = model(tensor)
    elapsed = time.time() - t0
    f.write(f"OK: heatmap shape={heatmap.shape}, time={elapsed:.2f}s\n")
    f.flush()

    f.write("ALL DONE\n")
