package boost

import (
	"errors"
	"math"
	"math/rand"

	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/metrics"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/tree"
)

// Classifier is a gradient-boosted ensemble for Bernoulli log-loss.
//
// F(x) is a log-odds score; p(x) = sigmoid(F(x)). Training follows
// Friedman (2001, Algorithm 2 / LogitBoost-style update):
//
//  1. F0 = log(p_bar / (1 - p_bar)), the log-odds of the base rate.
//  2. Pseudo-residuals r_i = y_i - p_i (negative gradient of log-loss).
//  3. Fit a regression tree to r by least squares (structure only).
//  4. Replace each leaf value with the Newton step
//     gamma = sum(r_i) / sum(p_i (1 - p_i)) over the leaf's samples,
//     which is the one-step minimiser of the log-loss in that leaf.
//  5. F += learningRate * gamma_leaf(x).
type Classifier struct {
	cfg        Config
	Init       float64 // F0, initial log-odds
	Trees      []*tree.Tree
	Importance []float64
}

// NewClassifier creates an unfitted classifier.
func NewClassifier(cfg Config) *Classifier { return &Classifier{cfg: cfg} }

func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}

// Fit trains on X/y (labels 0/1) with no validation tracking.
func (c *Classifier) Fit(X [][]float64, y []float64) error {
	_, err := c.FitHistory(X, y, nil, nil)
	return err
}

// FitHistory trains and returns per-iteration train/validation log-loss
// and validation AUC.
func (c *Classifier) FitHistory(X [][]float64, y []float64, XVal [][]float64, yVal []float64) ([]IterStat, error) {
	if err := c.cfg.validate(); err != nil {
		return nil, err
	}
	if len(X) == 0 || len(X) != len(y) {
		return nil, errors.New("boost: X and y must be non-empty and equal length")
	}
	pos := 0.0
	for _, v := range y {
		if v != 0 && v != 1 {
			return nil, errors.New("boost: classifier labels must be 0 or 1")
		}
		pos += v
	}
	pBar := pos / float64(len(y))
	pBar = math.Min(1-1e-15, math.Max(1e-15, pBar))
	c.Init = math.Log(pBar / (1 - pBar))

	d := len(X[0])
	rng := rand.New(rand.NewSource(c.cfg.Seed))
	score := make([]float64, len(y))
	for i := range score {
		score[i] = c.Init
	}
	var scoreVal []float64
	if XVal != nil {
		scoreVal = make([]float64, len(yVal))
		for i := range scoreVal {
			scoreVal[i] = c.Init
		}
	}
	rawImp := make([]float64, d)
	c.Trees = c.Trees[:0]
	history := make([]IterStat, 0, c.cfg.NEstimators)

	for m := 0; m < c.cfg.NEstimators; m++ {
		resid := make([]float64, len(y))
		prob := make([]float64, len(y))
		for i := range y {
			prob[i] = sigmoid(score[i])
			resid[i] = y[i] - prob[i]
		}
		idx := subsampleIdx(rng, len(y), c.cfg.Subsample)
		xs, rs := subset(X, resid, idx)
		t, err := tree.Fit(xs, rs, c.cfg.treeConfig())
		if err != nil {
			return nil, err
		}
		// Newton leaf refinement over ALL training rows (not just the
		// subsample), as in Friedman's formulation.
		type acc struct{ num, den float64 }
		leafAcc := map[*tree.Node]*acc{}
		for i, x := range X {
			leaf := t.LeafFor(x)
			a := leafAcc[leaf]
			if a == nil {
				a = &acc{}
				leafAcc[leaf] = a
			}
			a.num += resid[i]
			a.den += prob[i] * (1 - prob[i])
		}
		for leaf, a := range leafAcc {
			if a.den > 1e-12 {
				leaf.Value = a.num / a.den
			} else {
				leaf.Value = 0
			}
		}
		c.Trees = append(c.Trees, t)
		for f := range rawImp {
			rawImp[f] += t.Importance[f]
		}
		for i, x := range X {
			score[i] += c.cfg.LearningRate * t.PredictOne(x)
		}
		trainProb := make([]float64, len(y))
		for i := range score {
			trainProb[i] = sigmoid(score[i])
		}
		stat := IterStat{Iter: m + 1, TrainLoss: metrics.LogLoss(y, trainProb), ValLoss: math.NaN(), ValAUC: math.NaN()}
		if XVal != nil {
			valProb := make([]float64, len(yVal))
			for i, x := range XVal {
				scoreVal[i] += c.cfg.LearningRate * t.PredictOne(x)
				valProb[i] = sigmoid(scoreVal[i])
			}
			stat.ValLoss = metrics.LogLoss(yVal, valProb)
			stat.ValAUC = metrics.AUC(yVal, valProb)
		}
		history = append(history, stat)
	}
	c.Importance = normaliseImportance(rawImp)
	return history, nil
}

// PredictScore returns raw log-odds scores F(x) using all trees.
func (c *Classifier) PredictScore(X [][]float64) []float64 {
	return c.PredictScoreUpTo(X, len(c.Trees))
}

// PredictScoreUpTo returns log-odds scores using only the first k trees.
func (c *Classifier) PredictScoreUpTo(X [][]float64, k int) []float64 {
	if k < 0 {
		k = 0
	}
	if k > len(c.Trees) {
		k = len(c.Trees)
	}
	out := make([]float64, len(X))
	for i := range out {
		out[i] = c.Init
	}
	for m := 0; m < k; m++ {
		for i, x := range X {
			out[i] += c.cfg.LearningRate * c.Trees[m].PredictOne(x)
		}
	}
	return out
}

// PredictProba returns P(y=1|x) for each row of X.
func (c *Classifier) PredictProba(X [][]float64) []float64 {
	scores := c.PredictScore(X)
	out := make([]float64, len(scores))
	for i, s := range scores {
		out[i] = sigmoid(s)
	}
	return out
}

// Predict returns 0/1 labels at the 0.5 probability threshold.
func (c *Classifier) Predict(X [][]float64) []float64 {
	proba := c.PredictProba(X)
	out := make([]float64, len(proba))
	for i, p := range proba {
		if p >= 0.5 {
			out[i] = 1
		}
	}
	return out
}
