import torch, sys
sys.path.insert(0, ".")
from tracknet import TrackNetV3

print("Loading state dict...", flush=True)
state = torch.load("tracknetv3.pt", map_location="cpu")

if isinstance(state, dict):
    print(f"Top keys: {list(state.keys())[:5]}", flush=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
        print("Using model_state_dict", flush=True)

model = TrackNetV3(in_channels=9)

# Find matching and mismatching keys
model_keys = set(model.state_dict().keys())
state_keys = set(state.keys())

matching = model_keys & state_keys
missing = model_keys - state_keys
unexpected = state_keys - model_keys

print(f"\nMatching keys: {len(matching)}", flush=True)
print(f"Missing (model expects but weight has no): {len(missing)}", flush=True)
if missing:
    for k in sorted(missing)[:10]:
        print(f"  MISS: {k} ({list(model.state_dict()[k].shape)})", flush=True)
print(f"Unexpected (weight has but model doesn't): {len(unexpected)}", flush=True)
if unexpected:
    for k in sorted(unexpected)[:10]:
        print(f"  EXTRA: {k}", flush=True)

# Check shape mismatches
for k in matching:
    m_shape = list(model.state_dict()[k].shape)
    s_shape = list(state[k].shape)
    if m_shape != s_shape:
        print(f"  SHAPE MISMATCH: {k}: model{m_shape} vs weight{s_shape}", flush=True)

print("\nLoading with strict=False...", flush=True)
missing_info, unexpected_info = model.load_state_dict(state, strict=False)
if missing_info:
    print(f"Unloaded (missing): {missing_info}", flush=True)
if unexpected_info:
    print(f"Unloaded (unexpected): {unexpected_info}", flush=True)

print("\nDONE", flush=True)
