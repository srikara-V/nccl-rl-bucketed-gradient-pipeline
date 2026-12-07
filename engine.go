// Package pipeline schedules ordered gradient collectives and publishes policy snapshots.
package pipeline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
)

var (
	ErrStepActive  = errors.New("a training step is already active")
	ErrStalePolicy = errors.New("gradient policy version differs from step version")
	ErrStepClosed  = errors.New("training step is closed")
)

// Reducer sums equal-sized buffers in learner-rank order. Calls are serialized
// by the trainer. The result must contain one sum per input element.
type Reducer interface {
	Sum(context.Context, [][]float32) ([]float32, error)
}

// CPUReducer implements an in-process reference collective.
type CPUReducer struct{}

func (CPUReducer) Sum(ctx context.Context, ranks [][]float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ranks) == 0 {
		return nil, errors.New("empty rank set")
	}
	sum := make([]float32, len(ranks[0]))
	for _, rank := range ranks {
		if len(rank) != len(sum) {
			return nil, errors.New("rank buffer size mismatch")
		}
		for i, v := range rank {
			sum[i] += v
		}
	}
	return sum, nil
}

// Snapshot is a versioned copy of the policy weights.
type Snapshot struct {
	Version uint64
	Weights []float32
}

type Trainer struct {
	reducer    Reducer
	ranks      int
	bucketSize int
	rate       float32
	active     atomic.Bool
	policy     atomic.Pointer[Snapshot]
}

// NewTrainer splits the flat weight vector into buckets of at most bucketSize
// elements. Learners contribute mean gradients over equally sized minibatches.
func NewTrainer(initial []float32, ranks, bucketSize int, rate float32, reducer Reducer) (*Trainer, error) {
	if len(initial) == 0 || ranks < 1 || bucketSize < 1 || !(rate > 0) || !finite(rate) || reducer == nil {
		return nil, errors.New("invalid trainer configuration")
	}
	for _, weight := range initial {
		if !finite(weight) {
			return nil, errors.New("initial weights must be finite")
		}
	}
	t := &Trainer{reducer: reducer, ranks: ranks, bucketSize: bucketSize, rate: rate}
	t.policy.Store(&Snapshot{Weights: slices.Clone(initial)})
	return t, nil
}

// Snapshot can be called by rollout workers while collectives are in flight.
func (t *Trainer) Snapshot() Snapshot {
	p := t.policy.Load()
	return Snapshot{Version: p.Version, Weights: slices.Clone(p.Weights)}
}

type bucket struct {
	offset  int
	size    int
	ranks   [][]float32
	pending int
	ready   chan struct{}
}

type Step struct {
	base    *Snapshot
	buckets []bucket
	mu      sync.Mutex
	closed  bool
	done    chan struct{}
	err     error
}

// Begin starts one SGD step. Cancel ctx to abandon an incomplete step.
func (t *Trainer) Begin(ctx context.Context) (*Step, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !t.active.CompareAndSwap(false, true) {
		return nil, ErrStepActive
	}
	s := &Step{base: t.policy.Load(), done: make(chan struct{})}
	for offset := 0; offset < len(s.base.Weights); {
		size := min(t.bucketSize, len(s.base.Weights)-offset)
		s.buckets = append(s.buckets, bucket{
			offset: offset, size: size, ranks: make([][]float32, t.ranks),
			pending: t.ranks, ready: make(chan struct{}),
		})
		offset += size
	}
	go s.run(ctx, t)
	return s, nil
}

func (s *Step) Version() uint64 { return s.base.Version }

// Submit copies a gradient bucket. Ranks may submit concurrently and in any
// order. A rejected submission can be corrected and resubmitted.
func (s *Step) Submit(version uint64, rank, index int, gradient []float32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return ErrStepClosed
	}
	if version != s.base.Version {
		return ErrStalePolicy
	}
	if index < 0 || index >= len(s.buckets) {
		return fmt.Errorf("invalid bucket %d", index)
	}
	b := &s.buckets[index]
	if rank < 0 || rank >= len(b.ranks) || len(gradient) != b.size {
		return fmt.Errorf("invalid rank or gradient length for bucket %d", index)
	}
	if b.ranks[rank] != nil {
		return fmt.Errorf("duplicate submission from rank %d for bucket %d", rank, index)
	}
	for _, v := range gradient {
		if !finite(v) {
			return errors.New("gradient must be finite")
		}
	}
	b.ranks[rank] = slices.Clone(gradient)
	b.pending--
	if b.pending == 0 {
		close(b.ready)
	}
	return nil
}

// Wait returns once the step commits or aborts. All waiters see the same result.
func (s *Step) Wait() error {
	<-s.done
	return s.err
}

func (s *Step) run(ctx context.Context, t *Trainer) {
	s.err = s.reduce(ctx, t)
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	t.active.Store(false)
	close(s.done)
}

func (s *Step) reduce(ctx context.Context, t *Trainer) error {
	next := slices.Clone(s.base.Weights)
	for i := range s.buckets {
		b := &s.buckets[i]
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-b.ready:
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		sum, err := t.reducer.Sum(ctx, b.ranks)
		if err != nil {
			return fmt.Errorf("reduce bucket %d: %w", i, err)
		}
		if len(sum) != b.size {
			return fmt.Errorf("bucket %d: reducer returned %d elements, expected %d", i, len(sum), b.size)
		}
		for j, value := range sum {
			weight := next[b.offset+j] - t.rate*(value/float32(t.ranks))
			if !finite(weight) {
				return fmt.Errorf("bucket %d: non-finite updated weight", i)
			}
			next[b.offset+j] = weight
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	t.policy.Store(&Snapshot{Version: s.base.Version + 1, Weights: next})
	return nil
}

func finite(v float32) bool {
	return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0)
}
