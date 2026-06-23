import torch, sys, os
sys.path.insert(0, ".")

# Ensure output dir
os.makedirs("output", exist_ok=True)

f = open("output/match.txt", "w", buffering=1)

state = torch.load("tracknetv3.pt", map_location="cpu")
ckpt_keys = set(state["model"].keys())

from tracknet import TrackNetV3
model = TrackNetV3(in_channels=27)
model_keys = set(model.state_dict().keys())

matching = model_keys & ckpt_keys
missing = model_keys - ckpt_keys
unexpected = ckpt_keys - model_keys

f.write(f"Checkpoint keys: {len(ckpt_keys)}\n")
f.write(f"Model keys:      {len(model_keys)}\n")
f.write(f"Matching:        {len(matching)}\n")
f.write(f"Model missing:   {len(missing)}\n")
f.write(f"Ckpt extra:      {len(unexpected)}\n")
f.flush()

if missing:
    f.write("\n=== Missing ===\n")
    for k in sorted(missing):
        f.write(f"  {k}: {list(model.state_dict()[k].shape)}\n")
    f.flush()

if unexpected:
    f.write("\n=== Unexpected ===\n")
    for k in sorted(unexpected):
        f.write(f"  {k}: {list(state['model'][k].shape)}\n")
    f.flush()

if matching == model_keys and matching == ckpt_keys:
    f.write("\nPERFECT MATCH!\n")
elif matching == ckpt_keys:
    f.write("\nAll ckpt keys match\n")

f.close()
