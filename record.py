"""Retrain the balanced MoE of train.py with the reported settings and keep the weights for visualise.py."""
import torch

from moelm import Config
from train import load_data, run

chars, splits = load_data()
model, row = run("moe-8", Config(vocab=len(chars), experts=8), splits, steps=2500, bs=32, seed=0)
print(f"val {row['val_loss']:.4f} test {row['test_loss']:.4f}")
torch.save({k: v.half() for k, v in model.state_dict().items()}, "results/moe-8.pt")
