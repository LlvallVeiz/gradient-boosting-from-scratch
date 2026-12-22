// Package tree implements a CART regression tree from scratch.
//
// Splits are chosen by exhaustive search: for every feature and every
// midpoint between consecutive distinct sorted values, the split that
// maximises the reduction in sum of squared errors (variance reduction)
// wins. A leaf predicts the mean of its targets, which is the exact
// minimiser of squared error inside the leaf.
package tree

import (
	"errors"
	"math"
	"sort"
)

// Config controls tree growth (pre-pruning).
type Config struct {
	MaxDepth        int     // maximum depth; root is depth 0. <=0 means a single leaf.
	MinSamplesLeaf  int     // minimum samples allowed in each child leaf.
	MinSamplesSplit int     // minimum samples required to attempt a split.
	MinGain         float64 // minimum SSE reduction required to split.
}

// DefaultConfig returns shallow-tree defaults suited to boosting.
func DefaultConfig() Config {
	return Config{MaxDepth: 3, MinSamplesLeaf: 5, MinSamplesSplit: 10, MinGain: 1e-12}
}

func (c Config) validate() error {
	if c.MinSamplesLeaf < 1 {
		return errors.New("tree: MinSamplesLeaf must be >= 1")
	}
	if c.MinSamplesSplit < 2 {
		return errors.New("tree: MinSamplesSplit must be >= 2")
	}
	if c.MinGain < 0 {
		return errors.New("tree: MinGain must be >= 0")
	}
	return nil
}

// Node is one node of a regression tree.
type Node struct {
	Leaf      bool
	Value     float64 // leaf prediction (mean of targets in the leaf)
	Feature   int     // split feature (internal nodes)
	Threshold float64 // split threshold: left is x[Feature] <= Threshold
	Gain      float64 // SSE reduction achieved by this split
	Samples   int     // training samples reaching this node
	Left      *Node
	Right     *Node
}

// Tree is a fitted regression tree.
type Tree struct {
	Root       *Node
	NFeatures  int
	Importance []float64 // raw total SSE-reduction gain per feature
}

// Fit grows a regression tree on X (n x d) with targets y (n).
func Fit(X [][]float64, y []float64, cfg Config) (*Tree, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if len(X) == 0 || len(X) != len(y) {
		return nil, errors.New("tree: X and y must be non-empty and equal length")
	}
	d := len(X[0])
	if d == 0 {
		return nil, errors.New("tree: X must have at least one feature")
	}
	for i, row := range X {
		if len(row) != d {
			return nil, errors.New("tree: ragged X")
		}
		if math.IsNaN(y[i]) || math.IsInf(y[i], 0) {
			return nil, errors.New("tree: y contains NaN/Inf")
		}
	}
	idx := make([]int, len(X))
	for i := range idx {
		idx[i] = i
	}
	t := &Tree{NFeatures: d, Importance: make([]float64, d)}
	t.Root = t.build(X, y, idx, 0, cfg)
	return t, nil
}

func (t *Tree) build(X [][]float64, y []float64, idx []int, depth int, cfg Config) *Node {
	n := len(idx)
	sum := 0.0
	for _, i := range idx {
		sum += y[i]
	}
	node := &Node{Leaf: true, Value: sum / float64(n), Samples: n}
	if depth >= cfg.MaxDepth || n < cfg.MinSamplesSplit || n < 2*cfg.MinSamplesLeaf {
		return node
	}
	feat, thr, gain, ok := bestSplit(X, y, idx, cfg)
	if !ok || gain <= cfg.MinGain {
		return node
	}
	var left, right []int
	for _, i := range idx {
		if X[i][feat] <= thr {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	if len(left) < cfg.MinSamplesLeaf || len(right) < cfg.MinSamplesLeaf {
		return node
	}
	node.Leaf = false
	node.Feature = feat
	node.Threshold = thr
	node.Gain = gain
	t.Importance[feat] += gain
	node.Left = t.build(X, y, left, depth+1, cfg)
	node.Right = t.build(X, y, right, depth+1, cfg)
	return node
}

// bestSplit exhaustively searches every feature/threshold pair.
// SSE of a set S is sum(y^2) - sum(y)^2/|S|, so a sorted scan with
// running sums evaluates every candidate in O(n log n) per feature.
func bestSplit(X [][]float64, y []float64, idx []int, cfg Config) (int, float64, float64, bool) {
	n := len(idx)
	d := len(X[0])
	var totalSum, totalSq float64
	for _, i := range idx {
		totalSum += y[i]
		totalSq += y[i] * y[i]
	}
	parentSSE := totalSq - totalSum*totalSum/float64(n)
	if parentSSE <= 0 {
		return 0, 0, 0, false
	}
	bestGain := math.Inf(-1)
	bestFeat, bestThr, found := 0, 0.0, false
	order := make([]int, n)
	for f := 0; f < d; f++ {
		copy(order, idx)
		sort.Slice(order, func(a, b int) bool { return X[order[a]][f] < X[order[b]][f] })
		var leftSum, leftSq float64
		for k := 0; k < n-1; k++ {
			i := order[k]
			leftSum += y[i]
			leftSq += y[i] * y[i]
			leftN := k + 1
			rightN := n - leftN
			if leftN < cfg.MinSamplesLeaf || rightN < cfg.MinSamplesLeaf {
				continue
			}
			if X[order[k]][f] == X[order[k+1]][f] {
				continue // threshold must separate distinct values
			}
			rightSum := totalSum - leftSum
			rightSq := totalSq - leftSq
			leftSSE := leftSq - leftSum*leftSum/float64(leftN)
			rightSSE := rightSq - rightSum*rightSum/float64(rightN)
			gain := parentSSE - leftSSE - rightSSE
			if gain > bestGain {
				bestGain = gain
				bestFeat = f
				bestThr = 0.5 * (X[order[k]][f] + X[order[k+1]][f])
				found = true
			}
		}
	}
	return bestFeat, bestThr, bestGain, found
}

// LeafFor returns the leaf node that sample x falls into.
func (t *Tree) LeafFor(x []float64) *Node {
	node := t.Root
	for !node.Leaf {
		if x[node.Feature] <= node.Threshold {
			node = node.Left
		} else {
			node = node.Right
		}
	}
	return node
}

// PredictOne predicts the target for a single sample.
func (t *Tree) PredictOne(x []float64) float64 { return t.LeafFor(x).Value }

// Predict predicts targets for all rows of X.
func (t *Tree) Predict(X [][]float64) []float64 {
	out := make([]float64, len(X))
	for i, x := range X {
		out[i] = t.PredictOne(x)
	}
	return out
}

// Leaves returns all leaf nodes in left-to-right order.
func (t *Tree) Leaves() []*Node {
	var out []*Node
	var walk func(*Node)
	walk = func(n *Node) {
		if n.Leaf {
			out = append(out, n)
			return
		}
		walk(n.Left)
		walk(n.Right)
	}
	walk(t.Root)
	return out
}

// Depth returns the depth of the deepest leaf (root-only tree = 0).
func (t *Tree) Depth() int {
	var depth func(*Node) int
	depth = func(n *Node) int {
		if n.Leaf {
			return 0
		}
		l, r := depth(n.Left), depth(n.Right)
		if l > r {
			return l + 1
		}
		return r + 1
	}
	return depth(t.Root)
}
