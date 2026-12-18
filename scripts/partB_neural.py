"""Part B Stage 3: PyTorch MLP challenger for cancellation risk.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural.py
Needs models/cancel_pipeline.joblib and models/cancel_threshold.json (written by partB_cancel.py).
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.cleaning import read_split
from src.features import feature_step, get_freq_counts, make_preprocessor
from src.modeling import confusion_cells, cost_per_1000, prf_by_hand, sweep_thresholds
from src.utils import SEED, md_table, seed_everything, write_report

warnings.filterwarnings("ignore")
seed_everything(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

train, test = read_split("data/train.csv"), read_split("data/test.csv")
y_tr, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
freq = get_freq_counts(train)

# Same leak-free features and linear-family preprocessing (drop="first") as Stage 2, fitted on the training set, dense output.
prep = Pipeline([("features", feature_step(freq)), ("prep", make_preprocessor(linear=True))]).fit(train, y_tr)
X_all, X_te = prep.transform(train).astype(np.float32), prep.transform(test).astype(np.float32)
X_fit, X_val, y_fit, y_val = train_test_split(X_all, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)   # stratified 20% validation
D = X_fit.shape[1]
print(f"input features {D}; NN-train {len(X_fit)} (positives {int(y_fit.sum())}), validation {len(X_val)} (positives {int(y_val.sum())})")


class CancelMLP(nn.Module):
    """in -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1 (the output layer has no BN and no ReLU)."""
    def __init__(self, n_in: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):                 # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)


model = CancelMLP(D)
formula = (D * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32     # linear layers + BN scale and shift
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"parameter count: by formula {formula}, by sum(p.numel()) {counted} (equal)")

pos_weight = torch.tensor((y_fit == 0).sum() / (y_fit == 1).sum(), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)                      # sigmoid + BCE, positive class weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
gen = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit.astype(np.float32))), batch_size=256, shuffle=True, generator=gen)
Xv_t = torch.from_numpy(X_val)

def predict_logits(m, X):
    m.eval()
    with torch.no_grad():                                                      # evaluation without gradient tracking
        return m(X).numpy()

MAX_EPOCHS, PATIENCE = 60, 8
best_ap, best_epoch, best_state, wait, history = -1.0, 0, None, 0, []
stopped_early = False
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                                                  # 1. zero the gradients
        logits = model(xb)                                                     # 2. forward pass
        loss = criterion(logits, yb)                                           # 3. loss
        loss.backward()                                                        # 4. backward pass
        optimizer.step()                                                       # 5. optimiser step
        total += loss.item() * len(xb)
    train_loss = total / len(loader.dataset)
    val_ap = average_precision_score(y_val, predict_logits(model, Xv_t))
    lr_now = optimizer.param_groups[0]["lr"]                                   # learning rate used during this epoch
    history.append((epoch, train_loss, val_ap, lr_now))
    scheduler.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            stopped_early = True
            break
print(f"trained {len(history)} epochs; best validation PR-AUC {best_ap:.4f} at epoch {best_epoch}; early stopping {'triggered' if stopped_early else 'not triggered'}")

model.load_state_dict(best_state)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = CancelMLP(D)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = float(np.abs(predict_logits(model, Xv_t) - predict_logits(fresh, Xv_t)).max())
assert diff < 1e-6
size_mb = os.path.getsize("models/cancel_mlp.pt") / 1e6
assert size_mb < 25
print(f"checkpoint reload: max |logit difference| on validation set {diff:.2e} (asserted < 1e-6); file {size_mb:.4f} MB")

# --------------------------------------------------------------- comparison on the same test set
val_proba = 1 / (1 + np.exp(-predict_logits(model, Xv_t)))
_, thr_nn = sweep_thresholds(y_val, val_proba)                                 # NN threshold: cost on validation predictions
te_proba_nn = 1 / (1 + np.exp(-predict_logits(model, torch.from_numpy(X_te))))
s2 = joblib.load("models/cancel_pipeline.joblib")
meta = json.load(open("models/cancel_threshold.json"))
thr_s2 = meta["threshold"]
te_proba_s2 = s2.predict_proba(test)[:, 1]
rows = []
for name, proba, thr in [(f"Stage 2: {meta['model']}", te_proba_s2, thr_s2), ("Stage 3: PyTorch MLP 64-32", te_proba_nn, thr_nn)]:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_cells(y_te, pred)
    p, r, _ = prf_by_hand(tn, fp, fn, tp)
    rows.append((name, thr, average_precision_score(y_te, proba), r, p, cost_per_1000(y_te, pred)))
cmp = pd.DataFrame(rows, columns=["model", "threshold", "test PR-AUC", "recall", "precision", "cost INR/1000 orders"])
print(cmp.to_string(index=False))
s2_row, nn_row = rows
nn_better = nn_row[5] < s2_row[5] - 1e-9 and nn_row[2] >= s2_row[2]
if nn_better:
    rec = (f"Serve the neural network only if the lower cost justifies the extra machinery: it cuts expected cost from {s2_row[5]:.0f} to {nn_row[5]:.0f} INR per 1,000 orders "
           f"and raises PR-AUC ({nn_row[2]:.3f} vs {s2_row[2]:.3f}). It is however a black box, needs PyTorch in the serving image and cannot be explained order by order as simply as "
           "a linear model. Choose it if the gain survives monitoring.")
else:
    rec = (f"Serve the Stage 2 model ({meta['model']}). On the same test orders it has PR-AUC {s2_row[2]:.3f} against {nn_row[2]:.3f} for the network and an expected cost of "
           f"{s2_row[5]:.0f} against {nn_row[5]:.0f} INR per 1,000 orders, so the network does not earn its place. The Stage 2 model is also far easier to interpret "
           "(coefficients, SHAP), is a few kilobytes, loads without PyTorch and is cheaper to run and monitor. Revisit the network only if far more data or richer features arrive.")
assert len(rec.split()) <= 150, len(rec.split())
epoch_tab = pd.DataFrame(history, columns=["epoch", "train loss", "validation PR-AUC", "learning rate"])
lr_changes = sorted({h[3] for h in history})
parts = ["# Part B, Stage 3 - Neural-network challenger (PyTorch)",
         "All figures are printed by `scripts/partB_neural.py` (seed 42). Same leak-free features and training/test files as Stage 2 (preprocessing with `drop=\"first\"` encoding, dense arrays); "
         "the scaler and encoder statistics come from the whole training set (no labels involved), the network is trained on 80% of it and early-stopped on a stratified 20% validation set.",
         "## Architecture and parameter count",
         f"`CancelMLP(nn.Module)`: input {D} -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). Batch normalisation comes before the activation on both hidden layers; "
         "the output layer has neither batch normalisation nor ReLU. All linear layers use He (Kaiming normal) initialisation with zero biases.",
         f"Parameters by formula: ({D}x64+64) + (64x32+32) + (32x1+1) + BN scale and shift (2x64 + 2x32) = **{formula}**; by `sum(p.numel() for p in model.parameters())` = **{counted}**; asserted equal "
         "(batch-norm running mean/variance are buffers, not parameters).",
         "## Training setup",
         f"Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy) with `pos_weight` = negatives/positives of the training part = {float(pos_weight):.2f}. Optimiser: Adam (lr 1e-3, weight decay 1e-4). "
         "DataLoader: mini-batches of 256, shuffling on. Each batch runs the five steps in order: `zero_grad`, forward, loss, `backward`, `step`. Evaluation uses `torch.no_grad()`. "
         "Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.",
         "## Epoch log", md_table(epoch_tab, 5),
         f"The learning rate took the values {', '.join(f'{v:.6g}' for v in lr_changes)}; the scheduler halves it after 3 epochs without improvement. Best validation PR-AUC **{best_ap:.4f}** at epoch "
         f"**{best_epoch}**; early stopping {'**triggered** after epoch ' + str(len(history)) + ' (patience 8)' if stopped_early else 'did **not** trigger (the 60-epoch cap was reached)'}. The best weights were saved with "
         "`torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`.",
         f"Checkpoint check: the weights were reloaded into a freshly constructed `CancelMLP` and the validation-set logits match to within 1e-6 (max difference {diff:.2e}, asserted). File size {size_mb:.4f} MB.",
         "## Comparison on the same test set",
         "Each model uses its own cost-chosen threshold, never chosen on the test set: Stage 2 uses the threshold from training out-of-fold predictions (`models/cancel_threshold.json`); the network uses the "
         f"lowest-cost threshold on its validation predictions ({thr_nn:.2f}).", md_table(cmp, 4),
         "## Recommendation", rec]
write_report("reports/partB_neural_challenger.md", parts)
print("wrote reports/partB_neural_challenger.md")
