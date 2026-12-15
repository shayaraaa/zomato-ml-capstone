"""Part B Stage 3: PyTorch neural-network challenger for cancellation risk.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural_challenger.py
Needs models/cancel_pipeline.joblib from partB_cancel_model.py (its fitted preprocessing is reused).
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.reporting import md_table, write_report

SEED = 42
COST_MISS, COST_FALSE_ALARM = 120, 15
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)


def cost_per_1000(y_true, pred):
    missed = int(((y_true == 1) & (pred == 0)).sum())
    false_alarms = int(((y_true == 0) & (pred == 1)).sum())
    return (COST_MISS * missed + COST_FALSE_ALARM * false_alarms) / len(y_true) * 1000


class CancelMLP(nn.Module):
    """input -> [Linear 64 -> BatchNorm -> ReLU] -> [Linear 32 -> BatchNorm -> ReLU] -> Linear 1 (logit)."""

    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # He initialisation
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


# ---------------------------------------------------------------- data: Stage 2's fitted preprocessing
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_meta = json.load(open("models/cancel_threshold.json"))
prep = stage2[:-1]  # build_features + fitted ColumnTransformer
X_all = np.asarray(prep.transform(train), dtype=np.float32)
X_test = np.asarray(prep.transform(test), dtype=np.float32)
y_all = train["cancelled"].to_numpy().astype(np.float32)
y_test = test["cancelled"].to_numpy()
X_tr, X_val, y_tr, y_val = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
n_in = X_tr.shape[1]
print(f"Dense inputs: {n_in} features | train {len(y_tr)} / validation {len(y_val)} rows")

# ---------------------------------------------------------------- 17. network + parameter count
model = CancelMLP(n_in)
formula = (n_in * 64 + 64) + 2 * 64 + (64 * 32 + 32) + 2 * 32 + (32 * 1 + 1)
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"Parameters: formula {formula} = code {counted}")

# ---------------------------------------------------------------- 18. loss and optimiser
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max", factor=0.5, patience=3)
print(f"BCE pos_weight = {pos_weight:.4f}; Adam lr 1e-3; ReduceLROnPlateau(factor 0.5, patience 3)")

# ---------------------------------------------------------------- 19-20. training loop with early stopping
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))
Xv_t = torch.from_numpy(X_val)


def predict_logits(m, X):
    m.eval()
    with torch.no_grad():
        return m(torch.as_tensor(X)).numpy()


history, best_pr, best_epoch, wait, best_state = [], -1.0, 0, 0, None
PATIENCE, MAX_EPOCHS = 8, 60
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimiser.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(yb)
    val_logits = predict_logits(model, Xv_t)
    val_loss = float(loss_fn(torch.from_numpy(val_logits), torch.from_numpy(y_val)))
    val_pr = average_precision_score(y_val, val_logits)
    lr_now = optimiser.param_groups[0]["lr"]
    history.append({"epoch": epoch, "train_loss": total / len(y_tr), "val_loss": val_loss, "val_pr_auc": val_pr,
                    "lr": lr_now})
    print(f"epoch {epoch:>2} train_loss={total / len(y_tr):.4f} val_loss={val_loss:.4f} val_PR-AUC={val_pr:.4f} lr={lr_now:.2e}")
    scheduler.step(val_pr)
    if val_pr > best_pr:
        best_pr, best_epoch, wait = val_pr, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stop at epoch {epoch}; best epoch {best_epoch} (val PR-AUC {best_pr:.4f})")
            break
stopped_at = epoch
torch.save(best_state, "models/cancel_mlp.pt")
reloaded = CancelMLP(n_in)
reloaded.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
model.load_state_dict(best_state)
diff = float(np.max(np.abs(predict_logits(model, Xv_t) - predict_logits(reloaded, Xv_t))))
assert diff < 1e-6
print(f"Saved models/cancel_mlp.pt; reloaded validation logits max diff = {diff:.2e}")

# ---------------------------------------------------------------- 21. threshold on validation, compare on test
val_prob = 1 / (1 + np.exp(-predict_logits(reloaded, Xv_t)))
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
costs = [cost_per_1000(y_val, (val_prob >= t).astype(int)) for t in thresholds]
nn_t = float(thresholds[int(np.argmin(costs))])
print(f"MLP threshold chosen on validation = {nn_t:.2f} (val cost {min(costs):.2f})")

nn_prob = 1 / (1 + np.exp(-predict_logits(reloaded, X_test)))
s2_prob = stage2.predict_proba(test)[:, 1]
s2_t = stage2_meta["threshold"]
rows = []
for name, prob, t in [(f"Stage 2 best: {stage2_meta['model']}", s2_prob, s2_t), ("PyTorch MLP", nn_prob, nn_t)]:
    pred = (prob >= t).astype(int)
    rows.append({"model": name, "threshold": t, "pr_auc": average_precision_score(y_test, prob),
                 "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
                 "cost_per_1000": cost_per_1000(y_test, pred)})
cmp_df = pd.DataFrame(rows)
print(cmp_df.round(4).to_string(index=False))
s2, mlp = cmp_df.iloc[0], cmp_df.iloc[1]
mlp_wins = mlp.cost_per_1000 < s2.cost_per_1000 and mlp.pr_auc > s2.pr_auc

hist_df = pd.DataFrame(history)
rec = (f"Serve the **{'MLP' if mlp_wins else 'Stage 2 model'}**. "
       + (f"The MLP beats the Stage 2 model on both PR-AUC ({mlp.pr_auc:.3f} vs {s2.pr_auc:.3f}) and cost "
          f"(INR {mlp.cost_per_1000:.0f} vs {s2.cost_per_1000:.0f} per 1,000 orders), which outweighs its weaker "
          "interpretability." if mlp_wins else
          f"On the same test set the MLP reaches PR-AUC {mlp.pr_auc:.3f} against {s2.pr_auc:.3f} and costs INR "
          f"{mlp.cost_per_1000:.0f} per 1,000 orders against {s2.cost_per_1000:.0f}, so it adds no accuracy that pays "
          "for itself. ")
       + "The Stage 2 model is also easier to trust: its coefficients and the SHAP explanation tell an operations "
         "manager why an order is risky, while the network's "
       + f"{counted:,} weights do not. It is cheaper to run and maintain, too: a scikit-learn pipeline with no "
         "PyTorch runtime, no training schedule to babysit and a smaller container. With only about "
         f"{int(y_all.sum())} cancellations to learn from, a larger model has little extra signal to find.")
print(f"Recommendation ({len(rec.replace('**', '').split())} words)")

# ---------------------------------------------------------------- my interpretation (own words)
# Numbers quoted in these paragraphs are checked against the computed values below, so a re-run that
# changes a number fails loudly instead of leaving stale text.
OWN_WORDS = {
    'B12': (
        "We recommend serving the Stage 2 model. It's ahead on both measures that matter. Its PR-AUC is "
        "higher (0.331 against the MLP's 0.278), and it's cheaper on errors, costing 5443 per 1,000 orders "
        "against 5725. The neural network doesn't bring any gain that would justify its extra complexity. "
        'Stage 2 is also easier to trust: its coefficients and SHAP values show an operations manager why a '
        "particular order was flagged as risky. The network's 4,481 weights can't explain that. Stage 2 also "
        'costs less to run and maintain. With only about 626 cancellations to learn from, a bigger model just '
        "doesn't have much extra signal to find."
    ),
}
assert not mlp_wins and (round(s2.pr_auc, 3), round(mlp.pr_auc, 3)) == (0.331, 0.278)
assert (round(s2.cost_per_1000), round(mlp.cost_per_1000)) == (5443, 5725) and counted == 4481 and int(y_all.sum()) == 626
rec = OWN_WORDS['B12']
assert len(rec.split()) <= 150, 'the brief allows at most 150 words'
print(f"Recommendation in my words ({len(rec.split())} words)")

report = f"""# Part B Stage 3: Neural network challenger

All numbers are printed by `PYTHONPATH=. python scripts/partB_neural_challenger.py`.

## 17. Network

Inputs: Stage 2's fitted preprocessing (`build_features` + the fitted `ColumnTransformer` from
`models/cancel_pipeline.joblib`), converted to dense float32 arrays: **{n_in} features**.

`CancelMLP(nn.Module)`: Linear({n_in}→64) → BatchNorm → ReLU → Linear(64→32) → BatchNorm → ReLU → Linear(32→1),
one plain output unit (a logit). Linear weights use He (Kaiming normal) initialisation, biases start at zero.

Parameter count by formula:
({n_in}×64 + 64) + 2×64 + (64×32 + 32) + 2×32 + (32×1 + 1) = **{formula:,}**; counted in code: **{counted:,}** (asserted equal).
Each BatchNorm layer has a scale and a shift per unit, hence 2×64 and 2×32.

## 18. Loss and optimiser

`BCEWithLogitsLoss(pos_weight={pos_weight:.4f})`: each cancellation counts {pos_weight:.2f} times, the ratio of
kept to cancelled orders in the training part. Optimiser: Adam, learning rate 1e-3.

## 19-20. Training

Training rows are split 80/20 (stratified, seed 42) into {len(y_tr):,} training and {len(y_val):,} validation rows.
Shuffled batches of 256; per batch: zero gradients, forward pass, loss, backward pass, optimiser step. Validation
runs under `torch.no_grad()` in eval mode. `ReduceLROnPlateau` halves the learning rate after 3 epochs without a
better validation PR-AUC. Early stopping on validation PR-AUC, patience 8, at most 60 epochs.

{md_table(hist_df)}

Training stopped after epoch **{stopped_at}**; the best epoch was **{best_epoch}** (validation PR-AUC
{best_pr:.4f}). Those weights are saved in `models/cancel_mlp.pt`; reloaded into a new `CancelMLP` they give the
same validation logits (largest difference {diff:.1e}, asserted below 1e-6).

## 21. Comparison on the test set

The MLP's threshold was chosen by cost on the validation predictions ({nn_t:.2f}); the Stage 2 threshold
({s2_t:.2f}) came from its out-of-fold training predictions. The test set was used only for this table.

{md_table(cmp_df)}

### Recommendation

{rec}
"""
write_report("reports/partB_neural_challenger.md", report)
