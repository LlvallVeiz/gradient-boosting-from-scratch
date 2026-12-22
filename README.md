# gradient-boosting-from-scratch

Friedman's gradient boosting machine implemented from first principles
in Go — **standard library only**, no ML library. CART regression trees
(exhaustive variance-reduction split search), boosting for squared-error
regression and Bernoulli log-loss classification, shrinkage, seeded row
subsampling, split-gain feature importance, per-iteration
train/validation curves, and an early-stopping helper are all written
by hand and checked against hand-computed values.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Theory

Gradient boosting (Friedman, 2001) builds an additive model

```
F(x) = F0 + lr * (h1(x) + h2(x) + ... + hM(x))
```

one shallow regression tree at a time. Each tree `h_m` is fitted by
least squares to the **pseudo-residuals** — the negative gradient of
the loss at the current predictions — so the ensemble performs gradient
descent in function space:

- **Regression (squared loss):** `F0 = mean(y)`, pseudo-residual
  `r_i = y_i - F(x_i)`, leaf value = mean residual in the leaf.
- **Classification (log-loss):** `F` is a log-odds score,
  `p = sigmoid(F)`, `F0 = log(p_bar / (1 - p_bar))`, pseudo-residual
  `r_i = y_i - p_i`, and each leaf value is refined with one Newton
  step `gamma = sum(r_i) / sum(p_i (1 - p_i))` over the leaf.

Two regularisers keep the ensemble from memorising noise:

- **Shrinkage** (`LearningRate`, Friedman 2001): small steps, more
  trees — `lr = 0.05` with 300 trees beats `lr = 1` with a handful.
- **Row subsampling** (`Subsample`, Friedman 2002): each tree sees a
  random fraction (here 0.8) of the rows, sampled without replacement
  from a seeded RNG, so runs are reproducible.

Each base tree is a CART regression tree: at every node it tries every
feature and every midpoint between consecutive distinct sorted values,
keeping the split with the largest reduction in sum of squared errors.
Feature importance is the total split gain per feature, normalised to
sum to 1.

This is deliberately *not* XGBoost (Chen & Guestrin, 2016): no
second-order Taylor objective, no leaf-weight L2 penalty, no histogram
split finding, no sparsity handling. It is the original 2001 algorithm,
kept small enough to read end to end. See `docs/RESEARCH.md` for the
sources and `docs/DESIGN.md` for design decisions.

## Run it

Requires Go 1.23+ (module declares `go 1.23`). No dependencies to
download.

```sh
go run ./cmd/gbdemo            # single tree vs boosting, both benchmarks
go run ./examples/early-stopping
go test ./...                  # hand-computed + behaviour tests
go vet ./...
```

## Demo results (real output, seeded)

`go run ./cmd/gbdemo` — full output in `examples/output.txt`.

Regression, Friedman #1 function (`n=1200`, 800 train / 400 test,
10 features of which x6–x10 are pure noise, noise sigma = 1):

| model | test RMSE | test R2 |
|---|---|---|
| mean baseline | 5.0281 | — |
| single tree, depth 6 (62 leaves) | 2.9015 | 0.6667 |
| boosting, 300 trees, lr 0.05, depth 3, subsample 0.8 | **1.4670** | **0.9148** |

Test RMSE along the boosting curve: 4.8862 (iter 1) → 2.2998 (50) →
1.7979 (100) → 1.6306 (150) → 1.5668 (200) → 1.4670 (300). Feature
importance correctly concentrates on the five real features
(x4 = 0.357, x1 = 0.215, x2 = 0.214, x5 = 0.106, x3 = 0.094) and gives
the five noise features only 0.015 combined.

Classification, two moons (`n=900`, 600 train / 300 test, noise
sigma = 0.25):

| model | test log-loss | test AUC | test accuracy |
|---|---|---|---|
| single tree, depth 3 | 0.3351 | 0.9581 | 0.9000 |
| boosting, 200 trees, lr 0.10, depth 3, subsample 0.8 | **0.1307** | **0.9883** | **0.9567** |

Note the test log-loss bottoms out around iteration 100 (0.1190) and
then rises while AUC keeps creeping up — the classic sign that more
trees sharpen probabilities past the point of calibration. That is
what the early-stopping helper is for: on a separate
train/val/test split (`go run ./examples/early-stopping`, 800 trees at
lr 0.1), validation RMSE is best at iteration 387 and a patience-50
rule stops at 438.

## Layout

```
cmd/gbdemo/                 CLI demo: single tree vs boosting
examples/early-stopping/    validation-curve early-stopping example
examples/output.txt         captured demo output
internal/tree/              CART regression tree (split search, leaves)
internal/boost/             regressor + classifier + early stopping
internal/data/              Friedman #1 and two-moons generators, split
internal/metrics/           RMSE, MAE, R2, log-loss, accuracy, AUC
docs/RESEARCH.md            sources the implementation follows
docs/DESIGN.md              design decisions and trade-offs
```

## Tests

`go test ./...` covers, among others: a hand-computed stump split
(threshold 1.5, gain exactly 100, leaf values 0/10), exact fit of a
constant target, monotone train-loss decrease at full subsample,
seeded determinism under subsampling, initial log-odds `ln(3)` for a
3/4-positive label set, hand-computed AUC (0.75, plus tie = 0.5), and
the early-stopping rule on a hand-made curve.

## Limitations

- Exact greedy split search is O(n log n) per feature per node with no
  histogram approximation or parallelism — fine for teaching-scale
  data (thousands of rows), not for millions.
- Only squared loss and Bernoulli log-loss; no Huber/quantile losses,
  no multiclass, no sample weights, no missing-value handling.
- No leaf-weight regularisation or column subsampling (XGBoost-style);
  regularisation is shrinkage + row subsampling + shallow depth only.
- Feature importance is split-gain based, which is biased toward
  high-cardinality continuous features; permutation importance is not
  implemented.
- Models are not serialised; there is no save/load format.

## License

MIT — see `LICENSE`.
