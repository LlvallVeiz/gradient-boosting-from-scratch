// Package metrics implements regression and binary-classification
// metrics from scratch: RMSE, MAE, R^2, log-loss, accuracy and ROC AUC
// (Mann-Whitney rank statistic with tie correction).
package metrics

import (
	"math"
	"sort"
)

// RMSE is the root mean squared error between y and pred.
func RMSE(y, pred []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	var s float64
	for i := range y {
		d := y[i] - pred[i]
		s += d * d
	}
	return math.Sqrt(s / float64(len(y)))
}

// MAE is the mean absolute error between y and pred.
func MAE(y, pred []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	var s float64
	for i := range y {
		s += math.Abs(y[i] - pred[i])
	}
	return s / float64(len(y))
}

// R2 is the coefficient of determination of pred against y.
func R2(y, pred []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	mean := 0.0
	for _, v := range y {
		mean += v
	}
	mean /= float64(len(y))
	var ssRes, ssTot float64
	for i := range y {
		ssRes += (y[i] - pred[i]) * (y[i] - pred[i])
		ssTot += (y[i] - mean) * (y[i] - mean)
	}
	if ssTot == 0 {
		return math.NaN()
	}
	return 1 - ssRes/ssTot
}

// LogLoss is mean binary cross-entropy for labels y in {0,1} and
// probabilities p, clipped to [eps, 1-eps] for numerical safety.
func LogLoss(y, p []float64) float64 {
	const eps = 1e-15
	if len(y) == 0 {
		return math.NaN()
	}
	var s float64
	for i := range y {
		pi := math.Min(1-eps, math.Max(eps, p[i]))
		s += y[i]*math.Log(pi) + (1-y[i])*math.Log(1-pi)
	}
	return -s / float64(len(y))
}

// Accuracy is the fraction of labels matched at threshold 0.5.
func Accuracy(y, p []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	correct := 0
	for i := range y {
		label := 0.0
		if p[i] >= 0.5 {
			label = 1
		}
		if label == y[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(y))
}

// AUC is the ROC area under the curve via the Mann-Whitney U statistic:
// the probability that a random positive scores above a random negative,
// with ties counting one half. Returns NaN if only one class is present.
func AUC(y, score []float64) float64 {
	type item struct {
		score float64
		label float64
	}
	items := make([]item, len(y))
	var nPos, nNeg float64
	for i := range y {
		items[i] = item{score[i], y[i]}
		if y[i] == 1 {
			nPos++
		} else {
			nNeg++
		}
	}
	if nPos == 0 || nNeg == 0 {
		return math.NaN()
	}
	sort.Slice(items, func(a, b int) bool { return items[a].score < items[b].score })
	// Assign average ranks (1-based) within ties.
	rankSumPos := 0.0
	for i := 0; i < len(items); {
		j := i
		for j < len(items) && items[j].score == items[i].score {
			j++
		}
		avgRank := float64(i+1+j) / 2 // mean of ranks i+1..j
		for k := i; k < j; k++ {
			if items[k].label == 1 {
				rankSumPos += avgRank
			}
		}
		i = j
	}
	u := rankSumPos - nPos*(nPos+1)/2
	return u / (nPos * nNeg)
}
