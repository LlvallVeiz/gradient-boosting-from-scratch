# Design

## Package boundaries

- `internal/tree` — one CART regression tree. Knows nothing about
  boosting or losses; it fits targets by least squares. Exposes
  `LeafFor` so the classifier can rewrite leaf values after fitting
  tree structure to pseudo-residuals.
- `internal/boost` — the stagewise additive loop for both losses,
  shrinkage, subsampling, importance aggregation, per-iteration
  history, and the `BestIteration` early-stopping helper.
- `internal/data` — seeded synthetic generators and a seeded split.
  Determinism is a design requirement: every demo/test number in the
  README reproduces exactly.
- `internal/metrics` — RMSE/MAE/R2/log-loss/accuracy/AUC, each small
  enough to verify by hand.

No package depends on anything outside the standard library.

## Key decisions

**Exact split search.** Every feature × every midpoint between distinct
sorted values is evaluated with running sums (SSE via
`sum(y^2) - sum(y)^2/n`), giving O(n log n) per feature per node. No
histogram binning: exactness keeps the hand-computed tests meaningful
and the code short. The cost is speed on large data, accepted and
documented as a limitation.

**Tree structure vs leaf values are separate steps.** The tree package
fits structure and leaf means to whatever targets it is given. For
log-loss, the classifier then replaces leaf values with the Newton
step computed over *all* training rows (not only the subsample), as in
Friedman's formulation. This keeps one tree implementation for both
losses.

**History is returned, not printed.** `FitHistory` returns per-iteration
train/validation loss (and validation AUC for classification). The CLI
decides what to display; `BestIteration` consumes the same history for
early stopping, and `PredictUpTo(k)` applies an early-stopped ensemble
without refitting.

**Determinism.** Subsampling uses `math/rand` with an explicit seed
from `Config`. Same seed + same data ⇒ bit-identical predictions,
covered by a test. Data generators are likewise seeded.

**Importance = total split gain**, normalised to sum to 1, aggregated
across all trees. Simple and matches the split criterion, with the
known bias toward continuous features noted in the README limitations.

## Alternatives considered

- **Second-order (XGBoost-style) objective** — rejected: the point of
  this repo is the original first-order algorithm, readable end to end.
- **Histogram split finding** — rejected for the same reason; exact
  search is the reference behaviour the tests pin down.
- **Column subsampling** — left out to keep the config surface small;
  row subsampling + shrinkage + depth already demonstrate the
  regularisation story.
- **Model serialisation** — out of scope; trees are plain structs if a
  future version wants `encoding/gob` or JSON export.
