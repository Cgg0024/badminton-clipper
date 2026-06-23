import sys
print("Starting...", flush=True)

sys.path.insert(0, ".")

print("Importing modules...", flush=True)
from config import ClipperConfig
from analyzer import BadmintonAnalyzer
from clipper import VideoClipper
from pathlib import Path

print("Setting up config...", flush=True)
config = ClipperConfig(
    video_path="input.mp4"  # Replace with your video path,
    bgm_path="",
    output_dir="output",
)

print(f"Video exists: {Path(config.video_path).exists()}", flush=True)
print(f"Model path: {config.tracknet_model_path}", flush=True)

print("Initializing analyzer...", flush=True)
analyzer = BadmintonAnalyzer(config)
print("Analyzer ready!", flush=True)

print("Starting analysis...", flush=True)
rallies = analyzer.analyze()
print(f"Found {len(rallies)} rallies", flush=True)

if rallies:
    print("Clipping rallies...", flush=True)
    clipper = VideoClipper(config)
    for i, rally in enumerate(rallies):
        path = clipper.clip_rally(rally, i + 1)
        print(f"  Rally {i+1}: {path}", flush=True)
    print("Done!", flush=True)
else:
    print("No rallies found.", flush=True)
