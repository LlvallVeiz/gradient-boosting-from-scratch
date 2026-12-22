# Research notes

Sources this implementation follows. The goal is a faithful, readable
version of Friedman's original algorithm, not a production system.

## Primary sources

1. **Friedman, J. H. (2001). Greedy Function Approximation: A Gradient
   Boosting Machine.** *The Annals of Statistics*, 29(5), 1189–1232.
   https://doi.org/10.1214/aos/1013203451
   The defining paper. Boosting as stagewise additive modelling:
   at each iteration, compute pseudo-residuals (negative gradient of
   the loss), fit a base learner by least squares, choose per-leaf
   values by line search, and add the tree scaled by a shrinkage
   factor. This repo implements its squared-error regression and
   Bernoulli log-loss classification variants, including the Newton
   leaf update `sum(r) / sum(p(1-p))` for log-loss.

2. **Friedman, J. H. (2002). Stochastic Gradient Boosting.**
   *Computational Statistics & Data Analysis*, 38(4), 367–378.
   https://doi.org/10.1016/S0167-9473(01)00065-2
   Fitting each tree on a random subsample of rows drawn without
   replacement improves generalisation and speed. Implemented here as
   the `Subsample` config option (seeded, without replacement).

3. **Breiman, L. (2001). Random Forests.** *Machine Learning*, 45(1),
   5–32. https://doi.org/10.1023/A:1010933404324
   The contrast case: bagging averages many deep, decorrelated trees
   fitted in parallel on bootstrap samples, reducing variance.
   Boosting instead fits shallow trees sequentially to residuals,
   reducing bias (and, with shrinkage, variance too). Included so the
   two ensemble strategies are not confused with each other.

4. **Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting
   System.** *Proceedings of the 22nd ACM SIGKDD International
   Conference on Knowledge Discovery and Data Mining (KDD '16)*,
   785–794. https://doi.org/10.1145/2939672.2939785
   (arXiv:1603.02754, https://arxiv.org/abs/1603.02754)
   The modern descendant: second-order Taylor objective with explicit
   leaf-weight regularisation, sparsity-aware and histogram split
   finding, cache-aware parallel training. This repo intentionally
   omits those system/algorithmic layers and stays with the 2001
   first-order formulation; the paper is the reference for what a
   production implementation adds.

## Benchmarks used

- **Friedman #1** regression function,
  `y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + eps`,
  `x1..x10 ~ U(0,1)`, introduced in Friedman (1991, MARS paper) and
  used as a standard test problem in Friedman (2001). Only x1–x5
  matter, so it also validates feature importance.
- **Two moons**: two interleaving half-circles with Gaussian noise, a
  standard nonlinear binary-classification toy problem. The boundary
  cannot be captured by one shallow tree, which makes the boosting
  improvement visible.

## What was checked while implementing

- Pseudo-residual signs: for loss `0.5 (y - F)^2` the negative
  gradient is `y - F`; for log-loss with `p = sigmoid(F)` it is
  `y - p`. Fitting trees to these and adding them (scaled by the
  learning rate) is gradient descent on the loss.
- Initial model: `F0 = mean(y)` for squared loss and
  `F0 = log(p_bar / (1 - p_bar))` for log-loss are the exact constant
  minimisers of the respective losses.
- With full row usage and leaf-mean updates, squared-error training
  loss decreases monotonically for learning rate in (0, 1] — used as a
  test invariant.
- AUC is computed as the Mann–Whitney U statistic with average ranks
  for ties, verified on hand-computed cases.
