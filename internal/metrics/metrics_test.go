package metrics

import (
	"math"
	"testing"
)

func approx(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-12 {
		t.Errorf("%s: got %v, want %v", name, got, want)
	}
}

func TestRMSEHandComputed(t *testing.T) {
	// errors 0 and -2 -> MSE 2 -> RMSE sqrt(2)
	approx(t, "rmse", RMSE([]float64{1, 2}, []float64{1, 4}), math.Sqrt2)
	approx(t, "mae", MAE([]float64{1, 2}, []float64{1, 4}), 1)
	approx(t, "r2 perfect", R2([]float64{1, 2, 3}, []float64{1, 2, 3}), 1)
	// predicting the mean gives R2 = 0
	approx(t, "r2 mean", R2([]float64{1, 2, 3}, []float64{2, 2, 2}), 0)
}

func TestLogLossHandComputed(t *testing.T) {
	// y=1, p=0.5 -> -ln(0.5) = ln 2
	approx(t, "logloss", LogLoss([]float64{1}, []float64{0.5}), math.Log(2))
	// y=(1,0), p=(0.9,0.1) -> -ln(0.9)
	approx(t, "logloss2", LogLoss([]float64{1, 0}, []float64{0.9, 0.1}), -math.Log(0.9))
}

func TestAUCHandComputed(t *testing.T) {
	// Positives score 0.35, 0.8; negatives 0.1, 0.4.
	// Pairs: 0.35 beats 0.1, loses to 0.4; 0.8 beats both -> 3/4.
	approx(t, "auc", AUC([]float64{0, 0, 1, 1}, []float64{0.1, 0.4, 0.35, 0.8}), 0.75)
	// Perfect separation and perfect inversion.
	approx(t, "auc perfect", AUC([]float64{0, 1}, []float64{0.1, 0.9}), 1)
	approx(t, "auc inverted", AUC([]float64{0, 1}, []float64{0.9, 0.1}), 0)
	// A tie counts one half.
	approx(t, "auc tie", AUC([]float64{0, 1}, []float64{0.5, 0.5}), 0.5)
	if !math.IsNaN(AUC([]float64{1, 1}, []float64{0.5, 0.6})) {
		t.Error("single-class AUC should be NaN")
	}
}

func TestAccuracy(t *testing.T) {
	approx(t, "acc", Accuracy([]float64{0, 1, 1, 0}, []float64{0.1, 0.9, 0.4, 0.2}), 0.75)
}
