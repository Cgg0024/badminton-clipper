import sys, time, os
sys.path.insert(0, ".")

# Quick test: single forward pass
from tracknet import TrackNetV3
import torch
import numpy as np

print("Loading model...", flush=True)
model = TrackNetV3(in_channels=9)
state = torch.load("tracknetv3.pt", map_location="cpu")
if "model_state_dict" in state:
    state = state["model_state_dict"]
model.load_state_dict(state, strict=False)
model.eval()
print("Model loaded OK", flush=True)

print("Creating dummy input...", flush=True)
dummy = torch.randn(1, 9, 288, 288)
print(f"Input shape: {dummy.shape}, memory: {dummy.element_size() * dummy.nelement() / 1024 / 1024:.1f}MB", flush=True)

print("Running forward pass...", flush=True)
t0 = time.time()
with torch.no_grad():
    output = model(dummy)
elapsed = time.time() - t0
print(f"Output shape: {output.shape}", flush=True)
print(f"Forward pass: {elapsed:.2f}s", flush=True)
print("DONE", flush=True)
