// Package boost implements Friedman's gradient boosting machine
// (Friedman, 2001) from scratch on top of the internal/tree package.
//
// The model is an additive expansion F(x) = F0 + lr * sum_m h_m(x),
// where each weak learner h_m is a shallow regression tree fitted to the
// negative gradient ("pseudo-residuals") of the loss at the current
// predictions. Two losses are implemented:
//
//   - squared error for regression: pseudo-residual = y - F(x),
//     F0 = mean(y);
//   - Bernoulli log-loss for binary classification: pseudo-residual =
//     y - p(x), F0 = log-odds of the base rate, and leaf values are
//     refined with one Newton step (see classifier.go).
//
// Shrinkage (LearningRate) and row subsampling without replacement
// (Subsample, Friedman 2002) are the two regularisers.
package boost

import (
	"errors"
	"math"
	"math/rand"

	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/metrics"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/tree"
)

// Config holds the boosting hyperparameters.
type Config struct {
	NEstimators    int     // number of boosting iterations (trees)
	LearningRate   float64 // shrinkage factor in (0, 1]
	MaxDepth       int     // depth of each weak tree (typically 2-4)
	MinSamplesLeaf int     // minimum samples per leaf
	Subsample      float64 // row subsample fraction in (0, 1]; 1 = all rows
	Seed           int64   // RNG seed for subsampling (deterministic)
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{
		NEstimators:    300,
		LearningRate:   0.05,
		MaxDepth:       3,
		MinSamplesLeaf: 5,
		Subsample:      0.8,
		Seed:           42,
	}
}

func (c Config) validate() error {
	if c.NEstimators < 1 {
		return errors.New("boost: NEstimators must be >= 1")
	}
	if c.LearningRate <= 0 || c.LearningRate > 1 {
		return errors.New("boost: LearningRate must be in (0, 1]")
	}
	if c.MaxDepth < 1 {
		return errors.New("boost: MaxDepth must be >= 1")
	}
	if c.MinSamplesLeaf < 1 {
		return errors.New("boost: MinSamplesLeaf must be >= 1")
	}
	if c.Subsample <= 0 || c.Subsample > 1 {
		return errors.New("boost: Subsample must be in (0, 1]")
	}
	return nil
}

func (c Config) treeConfig() tree.Config {
	return tree.Config{
		MaxDepth:        c.MaxDepth,
		MinSamplesLeaf:  c.MinSamplesLeaf,
		MinSamplesSplit: 2 * c.MinSamplesLeaf,
		MinGain:         1e-12,
	}
}

// subsampleIdx returns the row indices used to fit one tree: all rows
// when frac == 1, otherwise a seeded sample without replacement.
func subsampleIdx(rng *rand.Rand, n int, frac float64) []int {
	if frac >= 1 {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		return idx
	}
	k := int(frac * float64(n))
	if k < 1 {
		k = 1
	}
	return rng.Perm(n)[:k]
}

func subset(X [][]float64, y []float64, idx []int) ([][]float64, []float64) {
	xs := make([][]float64, len(idx))
	ys := make([]float64, len(idx))
	for k, i := range idx {
		xs[k] = X[i]
		ys[k] = y[i]
	}
	return xs, ys
}

// normaliseImportance scales raw split gains to sum to 1.
func normaliseImportance(raw []float64) []float64 {
	out := make([]float64, len(raw))
	total := 0.0
	for _, v := range raw {
		total += v
	}
	if total <= 0 {
		return out
	}
	for i, v := range raw {
		out[i] = v / total
	}
	return out
}

// IterStat records train/validation loss after one boosting iteration.
type IterStat struct {
	Iter      int     // 1-based iteration number
	TrainLoss float64 // RMSE (regression) or log-loss (classification)
	ValLoss   float64 // same metric on validation data; NaN if none
	ValAUC    float64 // validation AUC (classification only); NaN otherwise
}

// Regressor is a gradient-boosted ensemble for squared-error loss.
type Regressor struct {
	cfg        Config
	Init       float64 // F0 = mean(y)
	Trees      []*tree.Tree
	Importance []float64 // normalised split-gain importance, sums to 1
}

// NewRegressor creates an unfitted regressor.
func NewRegressor(cfg Config) *Regressor { return &Regressor{cfg: cfg} }

// Fit trains on X/y with no validation tracking.
func (r *Regressor) Fit(X [][]float64, y []float64) error {
	_, err := r.FitHistory(X, y, nil, nil)
	return err
}

// FitHistory trains and returns per-iteration train (and validation, if
// XVal/yVal are given) RMSE, for learning-curve and early-stopping use.
func (r *Regressor) FitHistory(X [][]float64, y []float64, XVal [][]float64, yVal []float64) ([]IterStat, error) {
	if err := r.cfg.validate(); err != nil {
		return nil, err
	}
	if len(X) == 0 || len(X) != len(y) {
		return nil, errors.New("boost: X and y must be non-empty and equal length")
	}
	d := len(X[0])
	r.Init = 0
	for _, v := range y {
		r.Init += v
	}
	r.Init /= float64(len(y))

	rng := rand.New(rand.NewSource(r.cfg.Seed))
	pred := make([]float64, len(y))
	for i := range pred {
		pred[i] = r.Init
	}
	var predVal []float64
	if XVal != nil {
		predVal = make([]float64, len(yVal))
		for i := range predVal {
			predVal[i] = r.Init
		}
	}
	rawImp := make([]float64, d)
	r.Trees = r.Trees[:0]
	history := make([]IterStat, 0, r.cfg.NEstimators)

	for m := 0; m < r.cfg.NEstimators; m++ {
		resid := make([]float64, len(y))
		for i := range y {
			resid[i] = y[i] - pred[i] // negative gradient of 0.5*(y-F)^2
		}
		idx := subsampleIdx(rng, len(y), r.cfg.Subsample)
		xs, rs := subset(X, resid, idx)
		t, err := tree.Fit(xs, rs, r.cfg.treeConfig())
		if err != nil {
			return nil, err
		}
		r.Trees = append(r.Trees, t)
		for f := range rawImp {
			rawImp[f] += t.Importance[f]
		}
		for i, x := range X {
			pred[i] += r.cfg.LearningRate * t.PredictOne(x)
		}
		stat := IterStat{Iter: m + 1, TrainLoss: metrics.RMSE(y, pred), ValLoss: math.NaN(), ValAUC: math.NaN()}
		if XVal != nil {
			for i, x := range XVal {
				predVal[i] += r.cfg.LearningRate * t.PredictOne(x)
			}
			stat.ValLoss = metrics.RMSE(yVal, predVal)
		}
		history = append(history, stat)
	}
	r.Importance = normaliseImportance(rawImp)
	return history, nil
}

// Predict returns predictions for X using all fitted trees.
func (r *Regressor) Predict(X [][]float64) []float64 {
	return r.PredictUpTo(X, len(r.Trees))
}

// PredictUpTo predicts using only the first k trees (k clamped to
// [0, len(Trees)]), which is how an early-stopped model is applied.
func (r *Regressor) PredictUpTo(X [][]float64, k int) []float64 {
	if k < 0 {
		k = 0
	}
	if k > len(r.Trees) {
		k = len(r.Trees)
	}
	out := make([]float64, len(X))
	for i := range out {
		out[i] = r.Init
	}
	for m := 0; m < k; m++ {
		for i, x := range X {
			out[i] += r.cfg.LearningRate * r.Trees[m].PredictOne(x)
		}
	}
	return out
}

// BestIteration returns the 1-based iteration with the lowest validation
// loss in history, and the iteration at which an early-stopping rule
// with the given patience would have stopped (0 patience = stop at the
// first non-improvement). If validation never worsens for `patience`
// straight iterations, stopAt is the final iteration.
func BestIteration(history []IterStat, patience int) (best, stopAt int) {
	best, stopAt = 1, len(history)
	bestVal := math.Inf(1)
	sinceBest := 0
	for _, s := range history {
		if math.IsNaN(s.ValLoss) {
			continue
		}
		if s.ValLoss < bestVal {
			bestVal = s.ValLoss
			best = s.Iter
			sinceBest = 0
		} else {
			sinceBest++
			if sinceBest > patience {
				stopAt = s.Iter
				return best, stopAt
			}
		}
	}
	return best, stopAt
}
