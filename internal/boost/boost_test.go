package boost

import (
	"math"
	"testing"

	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/data"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/metrics"
)

// With a constant target, F0 = the constant and every residual is 0,
// so predictions must be exact and train RMSE exactly 0.
func TestRegressorExactConstant(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}, {4}, {5}}
	y := []float64{3.5, 3.5, 3.5, 3.5, 3.5, 3.5}
	cfg := Config{NEstimators: 10, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 1, Subsample: 1, Seed: 1}
	reg := NewRegressor(cfg)
	history, err := reg.FitHistory(X, y, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if reg.Init != 3.5 {
		t.Errorf("Init: got %v, want 3.5", reg.Init)
	}
	for _, s := range history {
		if s.TrainLoss != 0 {
			t.Errorf("iter %d train RMSE: got %v, want 0", s.Iter, s.TrainLoss)
		}
	}
	for _, p := range reg.Predict(X) {
		if p != 3.5 {
			t.Errorf("prediction: got %v, want 3.5", p)
		}
	}
}

// With full rows (subsample=1) and leaf-mean updates, squared-error
// training loss must decrease monotonically for learning rate in (0,1]:
// each step changes SSE by -(2*lr - lr^2) * ||h||^2 <= 0.
func TestRegressorTrainLossDecreases(t *testing.T) {
	X, y := data.Friedman1(400, 42, 1.0)
	cfg := Config{NEstimators: 100, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 5, Subsample: 1, Seed: 1}
	reg := NewRegressor(cfg)
	history, err := reg.FitHistory(X, y, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i < len(history); i++ {
		if history[i].TrainLoss > history[i-1].TrainLoss+1e-12 {
			t.Fatalf("train RMSE rose at iter %d: %v -> %v",
				history[i].Iter, history[i-1].TrainLoss, history[i].TrainLoss)
		}
	}
	if history[len(history)-1].TrainLoss >= history[0].TrainLoss {
		t.Error("final train RMSE should be below first-iteration RMSE")
	}
}

// Boosting must generalise far better than the mean baseline on
// Friedman #1, and must assign almost all importance to x1..x5.
func TestRegressorGeneralisesAndImportance(t *testing.T) {
	X, y := data.Friedman1(1200, 42, 1.0)
	xTrain, yTrain, xTest, yTest := data.Split(X, y, 1.0/3.0, 7)
	reg := NewRegressor(DefaultConfig())
	if err := reg.Fit(xTrain, yTrain); err != nil {
		t.Fatal(err)
	}
	rmse := metrics.RMSE(yTest, reg.Predict(xTest))
	if rmse > 1.6 {
		t.Errorf("test RMSE %.4f, want < 1.6 (noise sigma=1)", rmse)
	}
	sum := 0.0
	noiseImp := 0.0
	for f, imp := range reg.Importance {
		sum += imp
		if f >= 5 {
			noiseImp += imp
		}
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("importance sums to %v, want 1", sum)
	}
	if noiseImp > 0.1 {
		t.Errorf("noise features x6..x10 got %.3f importance, want < 0.1", noiseImp)
	}
}

// Same seed + subsampling must reproduce identical predictions.
func TestDeterminismWithSeed(t *testing.T) {
	X, y := data.Friedman1(300, 5, 1.0)
	cfg := Config{NEstimators: 50, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 5, Subsample: 0.5, Seed: 99}
	a, b := NewRegressor(cfg), NewRegressor(cfg)
	if err := a.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	if err := b.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	pa, pb := a.Predict(X), b.Predict(X)
	for i := range pa {
		if pa[i] != pb[i] {
			t.Fatalf("row %d differs between identical-seed fits: %v vs %v", i, pa[i], pb[i])
		}
	}
}

// F0 for the classifier is the log-odds of the base rate: 3/4 positive
// means Init = ln(3).
func TestClassifierInitialLogOdds(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}}
	y := []float64{1, 1, 1, 0}
	cfg := Config{NEstimators: 5, LearningRate: 0.1, MaxDepth: 1,
		MinSamplesLeaf: 1, Subsample: 1, Seed: 1}
	clf := NewClassifier(cfg)
	if err := clf.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	if math.Abs(clf.Init-math.Log(3)) > 1e-12 {
		t.Errorf("Init: got %v, want ln(3)=%v", clf.Init, math.Log(3))
	}
}

// On two moons, boosting must reach high AUC and lower log-loss than
// the first iteration, with probabilities strictly inside (0,1).
func TestClassifierTwoMoons(t *testing.T) {
	X, y := data.TwoMoons(900, 42, 0.25)
	xTrain, yTrain, xTest, yTest := data.Split(X, y, 1.0/3.0, 7)
	cfg := Config{NEstimators: 200, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 10, Subsample: 0.8, Seed: 42}
	clf := NewClassifier(cfg)
	history, err := clf.FitHistory(xTrain, yTrain, xTest, yTest)
	if err != nil {
		t.Fatal(err)
	}
	proba := clf.PredictProba(xTest)
	for _, p := range proba {
		if p <= 0 || p >= 1 {
			t.Fatalf("probability outside (0,1): %v", p)
		}
	}
	if auc := metrics.AUC(yTest, proba); auc < 0.95 {
		t.Errorf("test AUC %.4f, want >= 0.95", auc)
	}
	if acc := metrics.Accuracy(yTest, proba); acc < 0.9 {
		t.Errorf("test accuracy %.4f, want >= 0.9", acc)
	}
	last := history[len(history)-1]
	if last.TrainLoss >= history[0].TrainLoss {
		t.Errorf("train log-loss did not decrease: %v -> %v",
			history[0].TrainLoss, last.TrainLoss)
	}
	if last.ValAUC < 0.95 {
		t.Errorf("final val AUC %.4f, want >= 0.95", last.ValAUC)
	}
}

func TestClassifierRejectsBadLabels(t *testing.T) {
	cfg := DefaultConfig()
	clf := NewClassifier(cfg)
	if err := clf.Fit([][]float64{{0}, {1}}, []float64{0, 2}); err == nil {
		t.Error("label 2 should be rejected")
	}
}

func TestConfigValidation(t *testing.T) {
	X, y := data.Friedman1(20, 1, 0)
	bad := []Config{
		{NEstimators: 0, LearningRate: 0.1, MaxDepth: 3, MinSamplesLeaf: 1, Subsample: 1},
		{NEstimators: 1, LearningRate: 0, MaxDepth: 3, MinSamplesLeaf: 1, Subsample: 1},
		{NEstimators: 1, LearningRate: 1.5, MaxDepth: 3, MinSamplesLeaf: 1, Subsample: 1},
		{NEstimators: 1, LearningRate: 0.1, MaxDepth: 0, MinSamplesLeaf: 1, Subsample: 1},
		{NEstimators: 1, LearningRate: 0.1, MaxDepth: 3, MinSamplesLeaf: 0, Subsample: 1},
		{NEstimators: 1, LearningRate: 0.1, MaxDepth: 3, MinSamplesLeaf: 1, Subsample: 0},
		{NEstimators: 1, LearningRate: 0.1, MaxDepth: 3, MinSamplesLeaf: 1, Subsample: 1.5},
	}
	for i, cfg := range bad {
		if err := NewRegressor(cfg).Fit(X, y); err == nil {
			t.Errorf("bad config %d should be rejected", i)
		}
	}
}

// BestIteration on a hand-made curve: val loss 5,4,3,3.5,4,4.5 with
// patience 1 -> best is iter 3, stop fires at iter 5 (two worsenings).
func TestBestIteration(t *testing.T) {
	history := []IterStat{
		{Iter: 1, ValLoss: 5}, {Iter: 2, ValLoss: 4}, {Iter: 3, ValLoss: 3},
		{Iter: 4, ValLoss: 3.5}, {Iter: 5, ValLoss: 4}, {Iter: 6, ValLoss: 4.5},
	}
	best, stopAt := BestIteration(history, 1)
	if best != 3 || stopAt != 5 {
		t.Errorf("got best=%d stopAt=%d, want 3/5", best, stopAt)
	}
	// Monotonically improving curve never triggers the stop.
	improving := []IterStat{{Iter: 1, ValLoss: 3}, {Iter: 2, ValLoss: 2}, {Iter: 3, ValLoss: 1}}
	best, stopAt = BestIteration(improving, 0)
	if best != 3 || stopAt != 3 {
		t.Errorf("improving: got best=%d stopAt=%d, want 3/3", best, stopAt)
	}
}

// PredictUpTo(0) must return the constant Init everywhere.
func TestPredictUpToZero(t *testing.T) {
	X, y := data.Friedman1(100, 2, 1.0)
	reg := NewRegressor(DefaultConfig())
	if err := reg.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for _, p := range reg.PredictUpTo(X, 0) {
		if p != reg.Init {
			t.Errorf("PredictUpTo(0): got %v, want Init %v", p, reg.Init)
		}
	}
}
