import cv2

video_path = "input.mp4"  # Replace with your video path

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps if fps > 0 else 0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

with open("output\\video_info.txt", "w") as f:
    f.write(f"FPS: {fps}\n")
    f.write(f"Total frames: {total_frames}\n")
    f.write(f"Duration: {duration:.1f}s ({duration/60:.1f}min)\n")
    f.write(f"Resolution: {width}x{height}\n")
