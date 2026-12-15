# Part B Stage 3: Neural network challenger

All numbers are printed by `PYTHONPATH=. python scripts/partB_neural_challenger.py`.

## 17. Network

Inputs: Stage 2's fitted preprocessing (`build_features` + the fitted `ColumnTransformer` from
`models/cancel_pipeline.joblib`), converted to dense float32 arrays: **33 features**.

`CancelMLP(nn.Module)`: Linear(33→64) → BatchNorm → ReLU → Linear(64→32) → BatchNorm → ReLU → Linear(32→1),
one plain output unit (a logit). Linear weights use He (Kaiming normal) initialisation, biases start at zero.

Parameter count by formula:
(33×64 + 64) + 2×64 + (64×32 + 32) + 2×32 + (32×1 + 1) = **4,481**; counted in code: **4,481** (asserted equal).
Each BatchNorm layer has a scale and a shift per unit, hence 2×64 and 2×32.

## 18. Loss and optimiser

`BCEWithLogitsLoss(pos_weight=14.2774)`: each cancellation counts 14.28 times, the ratio of
kept to cancelled orders in the training part. Optimiser: Adam, learning rate 1e-3.

## 19-20. Training

Training rows are split 80/20 (stratified, seed 42) into 7,654 training and 1,914 validation rows.
Shuffled batches of 256; per batch: zero gradients, forward pass, loss, backward pass, optimiser step. Validation
runs under `torch.no_grad()` in eval mode. `ReduceLROnPlateau` halves the learning rate after 3 epochs without a
better validation PR-AUC. Early stopping on validation PR-AUC, patience 8, at most 60 epochs.

| epoch | train_loss | val_loss | val_pr_auc | lr |
|---|---|---|---|---|
| 1.0000 | 1.2731 | 1.1197 | 0.1952 | 0.0010 |
| 2.0000 | 1.1406 | 1.0669 | 0.2403 | 0.0010 |
| 3.0000 | 1.0934 | 1.0506 | 0.2608 | 0.0010 |
| 4.0000 | 1.0600 | 1.0347 | 0.2786 | 0.0010 |
| 5.0000 | 1.0315 | 1.0312 | 0.2865 | 0.0010 |
| 6.0000 | 1.0082 | 1.0250 | 0.2962 | 0.0010 |
| 7.0000 | 0.9891 | 1.0291 | 0.2991 | 0.0010 |
| 8.0000 | 0.9699 | 1.0349 | 0.2972 | 0.0010 |
| 9.0000 | 0.9525 | 1.0360 | 0.3022 | 0.0010 |
| 10.0000 | 0.9378 | 1.0459 | 0.2950 | 0.0010 |
| 11.0000 | 0.9299 | 1.0426 | 0.3023 | 0.0010 |
| 12.0000 | 0.9147 | 1.0557 | 0.2915 | 0.0010 |
| 13.0000 | 0.8950 | 1.0551 | 0.3026 | 0.0010 |
| 14.0000 | 0.8817 | 1.0698 | 0.3014 | 0.0010 |
| 15.0000 | 0.8672 | 1.0778 | 0.3004 | 0.0010 |
| 16.0000 | 0.8559 | 1.0867 | 0.2864 | 0.0010 |
| 17.0000 | 0.8414 | 1.0849 | 0.2970 | 0.0010 |
| 18.0000 | 0.8240 | 1.1042 | 0.2812 | 0.0005 |
| 19.0000 | 0.8147 | 1.1091 | 0.2826 | 0.0005 |
| 20.0000 | 0.8098 | 1.1119 | 0.2829 | 0.0005 |
| 21.0000 | 0.7992 | 1.1245 | 0.2706 | 0.0005 |

Training stopped after epoch **21**; the best epoch was **13** (validation PR-AUC
0.3026). Those weights are saved in `models/cancel_mlp.pt`; reloaded into a new `CancelMLP` they give the
same validation logits (largest difference 0.0e+00, asserted below 1e-6).

## 21. Comparison on the test set

The MLP's threshold was chosen by cost on the validation predictions (0.62); the Stage 2 threshold
(0.11) came from its out-of-fold training predictions. The test set was used only for this table.

| model | threshold | pr_auc | recall | precision | cost_per_1000 |
|---|---|---|---|---|---|
| Stage 2 best: (a) logistic default | 0.1100 | 0.3306 | 0.5478 | 0.2228 | 5443.1438 |
| PyTorch MLP | 0.6200 | 0.2777 | 0.5287 | 0.2054 | 5725.3344 |

### Recommendation

We recommend serving the Stage 2 model. It's ahead on both measures that matter. Its PR-AUC is higher (0.331 against the MLP's 0.278), and it's cheaper on errors, costing 5443 per 1,000 orders against 5725. The neural network doesn't bring any gain that would justify its extra complexity. Stage 2 is also easier to trust: its coefficients and SHAP values show an operations manager why a particular order was flagged as risky. The network's 4,481 weights can't explain that. Stage 2 also costs less to run and maintain. With only about 626 cancellations to learn from, a bigger model just doesn't have much extra signal to find.
