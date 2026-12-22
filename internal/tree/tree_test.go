package tree

import (
	"math"
	"testing"
)

func approx(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %v, want %v (tol %v)", name, got, want, tol)
	}
}

// Hand-computed stump: x = 0,1,2,3 and y = 0,0,10,10.
// Parent mean 5, parent SSE = 4*25 = 100. The split at 1.5 gives two
// pure leaves (SSE 0), so gain must be exactly 100 and leaf values 0/10.
func TestStumpHandComputed(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}}
	y := []float64{0, 0, 10, 10}
	tr, err := Fit(X, y, Config{MaxDepth: 1, MinSamplesLeaf: 1, MinSamplesSplit: 2})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Root.Leaf {
		t.Fatal("root should split")
	}
	if tr.Root.Feature != 0 {
		t.Errorf("feature: got %d, want 0", tr.Root.Feature)
	}
	approx(t, "threshold", tr.Root.Threshold, 1.5, 1e-12)
	approx(t, "gain", tr.Root.Gain, 100, 1e-9)
	approx(t, "left value", tr.Root.Left.Value, 0, 1e-12)
	approx(t, "right value", tr.Root.Right.Value, 10, 1e-12)
	approx(t, "importance", tr.Importance[0], 100, 1e-9)
	approx(t, "predict left", tr.PredictOne([]float64{0.2}), 0, 1e-12)
	approx(t, "predict right", tr.PredictOne([]float64{99}), 10, 1e-12)
}

// The split must pick the informative feature, not the noise feature.
func TestPicksInformativeFeature(t *testing.T) {
	X := [][]float64{{0, 5}, {1, 1}, {2, 9}, {3, 2}}
	y := []float64{0, 0, 10, 10}
	tr, err := Fit(X, y, Config{MaxDepth: 1, MinSamplesLeaf: 1, MinSamplesSplit: 2})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Root.Feature != 0 {
		t.Errorf("feature: got %d, want 0", tr.Root.Feature)
	}
}

// A constant target has zero SSE: no split, exact prediction.
func TestConstantTarget(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}}
	y := []float64{3.5, 3.5, 3.5, 3.5}
	tr, err := Fit(X, y, Config{MaxDepth: 5, MinSamplesLeaf: 1, MinSamplesSplit: 2})
	if err != nil {
		t.Fatal(err)
	}
	if !tr.Root.Leaf {
		t.Fatal("constant target should not split")
	}
	approx(t, "value", tr.PredictOne([]float64{42}), 3.5, 1e-12)
	if tr.Depth() != 0 || len(tr.Leaves()) != 1 {
		t.Errorf("depth/leaves: got %d/%d, want 0/1", tr.Depth(), len(tr.Leaves()))
	}
}

// MinSamplesLeaf must be respected by every leaf.
func TestMinSamplesLeafRespected(t *testing.T) {
	var X [][]float64
	var y []float64
	for i := 0; i < 40; i++ {
		X = append(X, []float64{float64(i)})
		y = append(y, float64(i*i%7))
	}
	tr, err := Fit(X, y, Config{MaxDepth: 10, MinSamplesLeaf: 5, MinSamplesSplit: 10})
	if err != nil {
		t.Fatal(err)
	}
	for _, leaf := range tr.Leaves() {
		if leaf.Samples < 5 {
			t.Errorf("leaf has %d samples, want >= 5", leaf.Samples)
		}
	}
	if tr.Depth() > 10 {
		t.Errorf("depth %d exceeds MaxDepth 10", tr.Depth())
	}
}

func TestFitRejectsBadInput(t *testing.T) {
	cfg := Config{MaxDepth: 1, MinSamplesLeaf: 1, MinSamplesSplit: 2}
	if _, err := Fit(nil, nil, cfg); err == nil {
		t.Error("empty input should error")
	}
	if _, err := Fit([][]float64{{1}, {2, 3}}, []float64{1, 2}, cfg); err == nil {
		t.Error("ragged X should error")
	}
	if _, err := Fit([][]float64{{1}}, []float64{math.NaN()}, cfg); err == nil {
		t.Error("NaN target should error")
	}
}
