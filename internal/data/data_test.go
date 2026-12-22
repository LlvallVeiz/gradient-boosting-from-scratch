package data

import "testing"

func TestFriedman1ShapeAndDeterminism(t *testing.T) {
	X1, y1 := Friedman1(50, 42, 1.0)
	X2, y2 := Friedman1(50, 42, 1.0)
	if len(X1) != 50 || len(X1[0]) != 10 || len(y1) != 50 {
		t.Fatalf("shape: got %dx%d, y %d", len(X1), len(X1[0]), len(y1))
	}
	for i := range X1 {
		if y1[i] != y2[i] {
			t.Fatalf("same seed must reproduce y exactly (row %d)", i)
		}
		for j, v := range X1[i] {
			if v < 0 || v > 1 {
				t.Fatalf("feature out of [0,1]: x[%d][%d]=%v", i, j, v)
			}
			if v != X2[i][j] {
				t.Fatalf("same seed must reproduce X exactly (row %d)", i)
			}
		}
	}
}

func TestTwoMoonsBalanced(t *testing.T) {
	X, y := TwoMoons(200, 42, 0.1)
	if len(X) != 200 || len(X[0]) != 2 {
		t.Fatalf("shape: got %dx%d", len(X), len(X[0]))
	}
	pos := 0
	for _, v := range y {
		if v == 1 {
			pos++
		} else if v != 0 {
			t.Fatalf("label must be 0/1, got %v", v)
		}
	}
	if pos != 100 {
		t.Errorf("positives: got %d, want 100", pos)
	}
}

func TestSplitSizesAndCoverage(t *testing.T) {
	X, y := Friedman1(100, 1, 0)
	xTrain, yTrain, xTest, yTest := Split(X, y, 0.25, 3)
	if len(yTrain) != 75 || len(yTest) != 25 || len(xTrain) != 75 || len(xTest) != 25 {
		t.Fatalf("sizes: train %d test %d", len(yTrain), len(yTest))
	}
}
