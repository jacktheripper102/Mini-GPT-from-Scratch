import sys

import torch

src = sys.argv[1] if len(sys.argv) > 1 else "../best.pt"
ck = torch.load(src, map_location="cpu", weights_only=True)
torch.save({"model": ck["model"], "config": ck["config"]}, "model_weights.pt")
print("saved model_weights.pt from", src, "| config:", ck["config"])
