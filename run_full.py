import sys, time

log = open("output\\run_log.txt", "w", buffering=1)

def log_print(msg):
    log.write(msg + "\n")
    log.flush()
    print(msg, flush=True)

log_print(f"=== Start at {time.strftime('%H:%M:%S')} ===")

sys.path.insert(0, ".")

log_print("Importing...")
try:
    from config import ClipperConfig
    from analyzer import BadmintonAnalyzer
    from clipper import VideoClipper
    from pathlib import Path
    log_print("OK")
except Exception as e:
    log_print(f"IMPORT FAIL: {e}")
    sys.exit(1)

video_path = "input.mp4"  # Replace with your video path

config = ClipperConfig(
    video_path=video_path,
    bgm_path="",
    output_dir="output",
)

log_print(f"Video: {video_path}")
log_print(f"Video exists: {Path(video_path).exists()}")
log_print(f"Model: {config.tracknet_model_path}")

log_print("Init analyzer...")
t0 = time.time()
try:
    analyzer = BadmintonAnalyzer(config)
    log_print(f"OK ({time.time() - t0:.1f}s)")
except Exception as e:
    log_print(f"FAIL: {e}")
    import traceback
    traceback.print_exc(file=log)
    sys.exit(1)

log_print("Running analyze()...")
t0 = time.time()
try:
    rallies = analyzer.analyze()
    elapsed = time.time() - t0
    log_print(f"OK: {len(rallies)} rallies in {elapsed:.1f}s ({elapsed/60:.1f}min)")
except Exception as e:
    elapsed = time.time() - t0
    log_print(f"FAIL after {elapsed:.1f}s: {e}")
    import traceback
    traceback.print_exc(file=log)
    sys.exit(1)

if rallies:
    log_print("Clipping rallies...")
    clipper = VideoClipper(config)
    for i, rally in enumerate(rallies):
        path = clipper.clip_rally(rally, i + 1)
        log_print(f"  Rally {i+1}: {path}")
    log_print("DONE")
else:
    log_print("No rallies found.")

log_print(f"=== End at {time.strftime('%H:%M:%S')} ===")
log.close()
