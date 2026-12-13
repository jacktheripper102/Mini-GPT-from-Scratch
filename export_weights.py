"""Turn a training checkpoint (best.pt) into the small weights-only model_weights.pt.

    python export_weights.py ../best.pt

Training checkpoints also hold optimizer state (~3x bigger); the Space does not need it.
"""
import sys

import torch

src = sys.argv[1] if len(sys.argv) > 1 else "../best.pt"
ck = torch.load(src, map_location="cpu", weights_only=True)
torch.save({"model": ck["model"], "config": ck["config"]}, "model_weights.pt")
print("saved model_weights.pt from", src, "| config:", ck["config"])
