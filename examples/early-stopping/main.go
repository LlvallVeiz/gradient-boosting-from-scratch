// Example: early stopping with a validation split.
//
// Trains far more trees than needed at a high learning rate, watches
// validation RMSE per iteration, and reports the best iteration and
// where a patience rule would have stopped.
//
// Run: go run ./examples/early-stopping
package main

import (
	"fmt"

	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/boost"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/data"
	"github.com/LlvallVeiz/gradient-boosting-from-scratch/internal/metrics"
)

func main() {
	X, y := data.Friedman1(1500, 123, 1.0)
	xTrain, yTrain, xRest, yRest := data.Split(X, y, 0.4, 1)
	xVal, yVal, xTest, yTest := data.Split(xRest, yRest, 0.5, 2)
	fmt.Printf("train=%d val=%d test=%d\n", len(yTrain), len(yVal), len(yTest))

	cfg := boost.Config{
		NEstimators: 800, LearningRate: 0.1, MaxDepth: 3,
		MinSamplesLeaf: 5, Subsample: 0.8, Seed: 42,
	}
	reg := boost.NewRegressor(cfg)
	history, err := reg.FitHistory(xTrain, yTrain, xVal, yVal)
	if err != nil {
		panic(err)
	}
	for _, s := range history {
		if s.Iter%100 == 0 {
			fmt.Printf("iter %3d  train RMSE=%.4f  val RMSE=%.4f\n",
				s.Iter, s.TrainLoss, s.ValLoss)
		}
	}
	best, stopAt := boost.BestIteration(history, 50)
	fmt.Printf("best iteration=%d (val RMSE=%.4f), patience-50 stop at=%d\n",
		best, history[best-1].ValLoss, stopAt)
	fmt.Printf("test RMSE using all %d trees: %.4f\n",
		cfg.NEstimators, metrics.RMSE(yTest, reg.Predict(xTest)))
	fmt.Printf("test RMSE using best %d trees: %.4f\n",
		best, metrics.RMSE(yTest, reg.PredictUpTo(xTest, best)))
}
