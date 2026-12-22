// Package data generates the synthetic benchmarks used by the demo and
// tests: the Friedman #1 regression function and a two-moons binary
// classification problem. Everything is seeded, so runs are reproducible.
package data

import (
	"math"
	"math/rand"
)

// Friedman1 generates n samples of the Friedman #1 function
// (Friedman, 1991; used in Friedman, 2001):
//
//	y = 10*sin(pi*x1*x2) + 20*(x3-0.5)^2 + 10*x4 + 5*x5 + eps
//
// with x1..x10 ~ Uniform(0,1) and eps ~ N(0, noise^2). Only the first
// five features matter; x6..x10 are pure noise features, which makes the
// dataset a clean test of feature importance.
func Friedman1(n int, seed int64, noise float64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		x := make([]float64, 10)
		for j := range x {
			x[j] = rng.Float64()
		}
		X[i] = x
		y[i] = 10*math.Sin(math.Pi*x[0]*x[1]) +
			20*(x[2]-0.5)*(x[2]-0.5) +
			10*x[3] + 5*x[4] +
			rng.NormFloat64()*noise
	}
	return X, y
}

// TwoMoons generates n samples from two interleaving half-circles
// (the classic "two moons" problem), half per class, with Gaussian
// noise of standard deviation `noise` added to both coordinates.
// Labels are 0 and 1. The boundary is nonlinear, so a single shallow
// tree struggles while boosting fits it well.
func TwoMoons(n int, seed int64, noise float64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		theta := rng.Float64() * math.Pi
		var px, py float64
		if i%2 == 0 { // upper moon, label 0
			px, py = math.Cos(theta), math.Sin(theta)
			y[i] = 0
		} else { // lower moon, label 1, shifted right and down
			px, py = 1-math.Cos(theta), 1-math.Sin(theta)-0.5
			y[i] = 1
		}
		X[i] = []float64{
			px + rng.NormFloat64()*noise,
			py + rng.NormFloat64()*noise,
		}
	}
	// Shuffle so class order is not alternating in a predictable way.
	rng.Shuffle(n, func(a, b int) {
		X[a], X[b] = X[b], X[a]
		y[a], y[b] = y[b], y[a]
	})
	return X, y
}

// Split shuffles (seeded) and splits X/y into train and test parts.
// frac is the test fraction in (0,1).
func Split(X [][]float64, y []float64, frac float64, seed int64) ([][]float64, []float64, [][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	idx := rng.Perm(len(X))
	nTest := int(frac * float64(len(X)))
	var xTrain, xTest [][]float64
	var yTrain, yTest []float64
	for k, i := range idx {
		if k < nTest {
			xTest = append(xTest, X[i])
			yTest = append(yTest, y[i])
		} else {
			xTrain = append(xTrain, X[i])
			yTrain = append(yTrain, y[i])
		}
	}
	return xTrain, yTrain, xTest, yTest
}
