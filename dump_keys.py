import torch

state = torch.load("tracknetv3.pt", map_location="cpu")
model_state = state["model"]

with open("output\\architecture.txt", "w") as f:
    f.write("=== FULL ARCHITECTURE ===\n")
    for k in sorted(model_state.keys()):
        shape = list(model_state[k].shape)
        total = 1
        for s in shape:
            total *= s
        f.write(f"  {k:55s}  shape={str(shape):25s}  elements={total:,}\n")

    total_params = sum(p.numel() for p in model_state.values())
    f.write(f"\nTotal params: {total_params:,}\n")

print("Done - see output/architecture.txt")
