"""Second-framework mini-example (task Y4, section 7.7): a small PyTorch MLP.

Same data and layer idea as Blue's classic baselines, deliberately kept short.
Run from the repository root:  python red/mini_pytorch/mlp.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
torch.manual_seed(42)
z = np.load(ROOT / "data" / "processed" / "unsw_suricata_dataset.npz", allow_pickle=True)
tensor = lambda key: torch.tensor(z[key].astype(np.float32))
X, y, X_val, y_val, X_test = (tensor(k) for k in ("X_train", "y_train_bin", "X_val", "y_val_bin", "X_test"))
y_test = z["y_test_bin"].astype(int)

model = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best, best_state, waited, epochs = float("inf"), None, 0, 0
for epoch in range(30):
    model.train()
    for batch in torch.randperm(len(X)).split(512):
        optimizer.zero_grad()
        loss_fn(model(X[batch]).squeeze(1), y[batch]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(X_val).squeeze(1), y_val).item()
    epochs = epoch + 1
    print(f"epoch {epochs:2d}  validation loss {val_loss:.4f}", flush=True)
    if val_loss < best - 1e-4:
        best, waited = val_loss, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        waited += 1
        if waited == 4:
            break

model.load_state_dict(best_state)
with torch.no_grad():
    p_val = torch.sigmoid(model(X_val).squeeze(1)).numpy()
    p_test = torch.sigmoid(model(X_test).squeeze(1)).numpy()
# The threshold is chosen on validation data only, never on the test set.
threshold = max(np.arange(0.05, 0.96, 0.01), key=lambda t: f1_score(y_val.numpy(), p_val >= t))
pred = (p_test >= threshold).astype(int)
fp, benign = int(((pred == 1) & (y_test == 0)).sum()), int((y_test == 0).sum())
result = {
    "framework": f"PyTorch {torch.__version__}", "data": "UNSW-NB15, unsw_suricata profile",
    "epochs": epochs, "threshold": round(float(threshold), 2),
    "precision": round(float(precision_score(y_test, pred)), 4),
    "recall": round(float(recall_score(y_test, pred)), 4),
    "f1": round(float(f1_score(y_test, pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
    "false_positive_rate": round(fp / benign, 4),
}
(Path(__file__).parent / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
