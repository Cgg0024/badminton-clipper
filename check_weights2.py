import torch, sys
sys.path.insert(0, ".")
from tracknet import TrackNetV3

state = torch.load("tracknetv3.pt", map_location="cpu")
model_state = state["model"]

print(f"Checkpoint 'model' keys (first 10):")
for k in sorted(model_state.keys())[:10]:
    print(f"  {k}: {list(model_state[k].shape)}")

print(f"\nTotal checkpoint keys: {len(model_state)}")

model = TrackNetV3(in_channels=9)
model_keys = set(model.state_dict().keys())

matching = model_keys & set(model_state.keys())
missing = model_keys - set(model_state.keys())
unexpected = set(model_state.keys()) - model_keys

print(f"\nMatching: {len(matching)}")
print(f"Missing: {len(missing)}")
print(f"Unexpected: {len(unexpected)}")

if missing:
    print(f"\nFirst 10 missing keys:")
    for k in sorted(missing)[:10]:
        print(f"  {k}: {list(model.state_dict()[k].shape)}")

if unexpected:
    print(f"\nFirst 10 unexpected keys:")
    for k in sorted(unexpected)[:10]:
        print(f"  {k}: {list(model_state[k].shape)}")

print("\nDONE")
