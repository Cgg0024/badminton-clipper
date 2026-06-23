import torch, sys, time
sys.path.insert(0, ".")
from tracknet import TrackNetWrapper

f = open("output/test2.txt", "w", buffering=1)

f.write("Loading model...\n")
f.flush()
t0 = time.time()
tracker = TrackNetWrapper("tracknetv3.pt", 288, "cpu")
f.write(f"Loaded in {time.time()-t0:.1f}s\n")
f.flush()

f.write("\nTesting forward pass...\n")
f.flush()
dummy = torch.randn(1, 27, 288, 288)
t0 = time.time()
with torch.no_grad():
    out = tracker.model(dummy)
f.write(f"Forward: {time.time()-t0:.2f}s, output shape={list(out.shape)}\n")
f.flush()

f.write("\nModel state dict keys (first 20):\n")
for k in sorted(tracker.model.state_dict().keys())[:20]:
    f.write(f"  {k}\n")
f.write("\nDONE\n")
f.close()
