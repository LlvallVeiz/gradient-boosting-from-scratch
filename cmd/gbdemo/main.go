// Command gbdemo compares a single CART tree against gradient boosting
// on two seeded synthetic benchmarks:
//
//  1. Regression: Friedman #1 function (10 features, 5 relevant).
//  2. Classification: two moons (nonlinear boundary).
//
// Run: go run ./cmd/gbdemo
package main

import (
	"fmt"

	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/boost"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/data"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/metrics"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/tree"
)

func main() {
	regressionDemo()
	fmt.Println()
	classificationDemo()
}

func regressionDemo() {
	fmt.Println("=== Regression: Friedman #1 (n=1200, noise sigma=1) ===")
	X, y := data.Friedman1(1200, 42, 1.0)
	xTrain, yTrain, xTest, yTest := data.Split(X, y, 1.0/3.0, 7)
	fmt.Printf("train=%d test=%d features=%d (x6..x10 are pure noise)\n",
		len(yTrain), len(yTest), len(X[0]))

	// Baseline: predict the training mean.
	mean := 0.0
	for _, v := range yTrain {
		mean += v
	}
	mean /= float64(len(yTrain))
	meanPred := make([]float64, len(yTest))
	for i := range meanPred {
		meanPred[i] = mean
	}
	fmt.Printf("mean baseline        test RMSE=%.4f\n", metrics.RMSE(yTest, meanPred))

	// Single deep tree.
	single, err := tree.Fit(xTrain, yTrain, tree.Config{
		MaxDepth: 6, MinSamplesLeaf: 5, MinSamplesSplit: 10, MinGain: 1e-12,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("single tree (d=6)    test RMSE=%.4f  R2=%.4f  leaves=%d\n",
		metrics.RMSE(yTest, single.Predict(xTest)),
		metrics.R2(yTest, single.Predict(xTest)),
		len(single.Leaves()))

	// Gradient boosting with a validation curve taken from the test set
	// purely to display the learning curve (not for model selection).
	cfg := boost.DefaultConfig() // 300 trees, lr=0.05, depth=3, subsample=0.8
	reg := boost.NewRegressor(cfg)
	history, err := reg.FitHistory(xTrain, yTrain, xTest, yTest)
	if err != nil {
		panic(err)
	}
	fmt.Printf("boosting (%d trees, lr=%.2f, depth=%d, subsample=%.1f)\n",
		cfg.NEstimators, cfg.LearningRate, cfg.MaxDepth, cfg.Subsample)
	for _, s := range history {
		if s.Iter == 1 || s.Iter%50 == 0 {
			fmt.Printf("  iter %3d  train RMSE=%.4f  test RMSE=%.4f\n",
				s.Iter, s.TrainLoss, s.ValLoss)
		}
	}
	pred := reg.Predict(xTest)
	fmt.Printf("boosting final       test RMSE=%.4f  R2=%.4f  MAE=%.4f\n",
		metrics.RMSE(yTest, pred), metrics.R2(yTest, pred), metrics.MAE(yTest, pred))
	fmt.Print("feature importance: ")
	for f, imp := range reg.Importance {
		fmt.Printf("x%d=%.3f ", f+1, imp)
	}
	fmt.Println()
}

func classificationDemo() {
	fmt.Println("=== Classification: two moons (n=900, noise sigma=0.25) ===")
	X, y := data.TwoMoons(900, 42, 0.25)
	xTrain, yTrain, xTest, yTest := data.Split(X, y, 1.0/3.0, 7)
	fmt.Printf("train=%d test=%d\n", len(yTrain), len(yTest))

	// Single shallow tree on 0/1 labels (regression tree as classifier).
	single, err := tree.Fit(xTrain, yTrain, tree.Config{
		MaxDepth: 3, MinSamplesLeaf: 5, MinSamplesSplit: 10, MinGain: 1e-12,
	})
	if err != nil {
		panic(err)
	}
	sp := single.Predict(xTest)
	fmt.Printf("single tree (d=3)    test log-loss=%.4f  AUC=%.4f  acc=%.4f\n",
		metrics.LogLoss(yTest, sp), metrics.AUC(yTest, sp), metrics.Accuracy(yTest, sp))

	cfg := boost.Config{
		NEstimators: 200, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 10, Subsample: 0.8, Seed: 42,
	}
	clf := boost.NewClassifier(cfg)
	history, err := clf.FitHistory(xTrain, yTrain, xTest, yTest)
	if err != nil {
		panic(err)
	}
	fmt.Printf("boosting (%d trees, lr=%.2f, depth=%d, subsample=%.1f)\n",
		cfg.NEstimators, cfg.LearningRate, cfg.MaxDepth, cfg.Subsample)
	for _, s := range history {
		if s.Iter == 1 || s.Iter%50 == 0 {
			fmt.Printf("  iter %3d  train log-loss=%.4f  test log-loss=%.4f  test AUC=%.4f\n",
				s.Iter, s.TrainLoss, s.ValLoss, s.ValAUC)
		}
	}
	proba := clf.PredictProba(xTest)
	fmt.Printf("boosting final       test log-loss=%.4f  AUC=%.4f  acc=%.4f\n",
		metrics.LogLoss(yTest, proba), metrics.AUC(yTest, proba), metrics.Accuracy(yTest, proba))
	fmt.Printf("feature importance: x1=%.3f x2=%.3f\n", clf.Importance[0], clf.Importance[1])
}
