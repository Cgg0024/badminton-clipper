import torch, sys, os
sys.path.insert(0, ".")

os.makedirs("output", exist_ok=True)
f = open("output/verify_load.txt", "w", buffering=1)

state = torch.load("tracknetv3.pt", map_location="cpu")
ckpt_state = state["model"]

from tracknet import TrackNetV3, TrackNetWrapper

model = TrackNetV3(in_channels=27)

# Check BEFORE loading
pre_weight = model.down_block_1.conv_1.conv.weight.clone().sum().item()

# Load
model_dict = model.state_dict()
loaded = 0
for k, v in ckpt_state.items():
    if k in model_dict and model_dict[k].shape == v.shape:
        loaded += 1

model.load_state_dict({k: v for k, v in ckpt_state.items() if k in model_dict and model_dict[k].shape == v.shape}, strict=False)

# Check AFTER loading
post_weight = model.down_block_1.conv_1.conv.weight.clone().sum().item()

f.write(f"Model keys:  {len(model_dict)}\n")
f.write(f"Ckpt keys:   {len(ckpt_state)}\n")
f.write(f"Loaded:      {loaded}\n")
f.write(f"\nBefore load: sum={pre_weight:.6f}\n")
f.write(f"After load:  sum={post_weight:.6f}\n")
f.write(f"Delta:       {abs(post_weight - pre_weight):.6f}\n")

if abs(post_weight - pre_weight) > 1e-6:
    f.write("\nWeights LOADED correctly!\n")
else:
    f.write("\nWARNING: Weights may NOT have loaded!\n")

# Also test with wrapper to see its logging
f.write("\n=== Testing Wrapper ===\n")
tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
f.write("Wrapper test done\n")

f.close()
