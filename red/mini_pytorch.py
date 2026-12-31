"""Mini-exemple avec le second framework (7.7) : le meme reseau en PyTorch.
Mini example with the second framework: the same network in PyTorch.
    python blue/train.py melange   (d'abord / first)
    python red/mini_pytorch.py
"""
import json
import sys

sys.path.insert(0, "blue")
import numpy as np
import torch
from torch import nn

from train import balanced_threshold, measure

torch.manual_seed(42)
torch.set_num_threads(3)
data = np.load("models/unsw_donnees.npz")
X, y = torch.tensor(data["X"]), torch.tensor(data["y"], dtype=torch.float32)
model = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer, loss = torch.optim.Adam(model.parameters()), nn.BCEWithLogitsLoss()
for epoch in range(12):
    model.train()
    for rows in torch.randperm(len(y)).split(512):
        optimizer.zero_grad()
        loss(model(X[rows]).squeeze(1), y[rows]).backward()
        optimizer.step()
model.eval()
with torch.no_grad():
    score = lambda part: torch.sigmoid(model(torch.tensor(data[part]))).squeeze(1).numpy()
    limit = balanced_threshold(data["yv"], score("Xv"))
    result = measure(data["yt"], score("Xt") >= limit)
json.dump(result, open("reports/pytorch.json", "w"), indent=2)
print("PYTORCH", result)
