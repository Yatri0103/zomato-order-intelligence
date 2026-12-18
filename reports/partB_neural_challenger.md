# Part B, Stage 3 - Neural-network challenger (PyTorch)

All figures are printed by `scripts/partB_neural.py` (seed 42). Same leak-free features and training/test files as Stage 2 (preprocessing with `drop="first"` encoding, dense arrays); the scaler and encoder statistics come from the whole training set (no labels involved), the network is trained on 80% of it and early-stopped on a stratified 20% validation set.

## Architecture and parameter count

`CancelMLP(nn.Module)`: input 32 -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). Batch normalisation comes before the activation on both hidden layers; the output layer has neither batch normalisation nor ReLU. All linear layers use He (Kaiming normal) initialisation with zero biases.

Parameters by formula: (32x64+64) + (64x32+32) + (32x1+1) + BN scale and shift (2x64 + 2x32) = **4417**; by `sum(p.numel() for p in model.parameters())` = **4417**; asserted equal (batch-norm running mean/variance are buffers, not parameters).

## Training setup

Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy) with `pos_weight` = negatives/positives of the training part = 14.28. Optimiser: Adam (lr 1e-3, weight decay 1e-4). DataLoader: mini-batches of 256, shuffling on. Each batch runs the five steps in order: `zero_grad`, forward, loss, `backward`, `step`. Evaluation uses `torch.no_grad()`. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.

## Epoch log

| epoch | train loss | validation PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.37254 | 0.18942 | 0.00100 |
| 2 | 1.15192 | 0.24335 | 0.00100 |
| 3 | 1.09005 | 0.26149 | 0.00100 |
| 4 | 1.06405 | 0.27864 | 0.00100 |
| 5 | 1.02883 | 0.28672 | 0.00100 |
| 6 | 1.00759 | 0.29501 | 0.00100 |
| 7 | 0.99000 | 0.29449 | 0.00100 |
| 8 | 0.96683 | 0.28904 | 0.00100 |
| 9 | 0.94983 | 0.28649 | 0.00100 |
| 10 | 0.93508 | 0.28831 | 0.00100 |
| 11 | 0.92227 | 0.28703 | 0.00050 |
| 12 | 0.91224 | 0.28619 | 0.00050 |
| 13 | 0.90434 | 0.28957 | 0.00050 |
| 14 | 0.89474 | 0.29068 | 0.00050 |

The learning rate took the values 0.0005, 0.001; the scheduler halves it after 3 epochs without improvement. Best validation PR-AUC **0.2950** at epoch **6**; early stopping **triggered** after epoch 14 (patience 8). The best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`.

Checkpoint check: the weights were reloaded into a freshly constructed `CancelMLP` and the validation-set logits match to within 1e-6 (max difference 0.00e+00, asserted). File size 0.0241 MB.

## Comparison on the same test set

Each model uses its own cost-chosen threshold, never chosen on the test set: Stage 2 uses the threshold from training out-of-fold predictions (`models/cancel_threshold.json`); the network uses the lowest-cost threshold on its validation predictions (0.68).

| model | threshold | test PR-AUC | recall | precision | cost INR/1000 orders |
|---|---|---|---|---|---|
| Stage 2: (a) LogReg default | 0.1300 | 0.3334 | 0.5414 | 0.2632 | 5104.5151 |
| Stage 3: PyTorch MLP 64-32 | 0.6800 | 0.2900 | 0.4586 | 0.2609 | 5543.4783 |

## Recommendation

Serve the Stage 2 model ((a) LogReg default). On the same test orders it has PR-AUC 0.333 against 0.290 for the network and an expected cost of 5105 against 5543 INR per 1,000 orders, so the network does not earn its place. The Stage 2 model is also far easier to interpret (coefficients, SHAP), is a few kilobytes, loads without PyTorch and is cheaper to run and monitor. Revisit the network only if far more data or richer features arrive.
