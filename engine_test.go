package pipeline_test

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"testing"
	"time"

	pipeline "github.com/srikara-V/nccl-rl-pipeline"
)

type reducerFunc func(context.Context, [][]float32) ([]float32, error)

func (f reducerFunc) Sum(ctx context.Context, ranks [][]float32) ([]float32, error) {
	return f(ctx, ranks)
}

func TestBucketedMatchesFlatUpdate(t *testing.T) {
	gradients := [][]float32{{2, 4, 6, 8, 10}, {4, 8, 10, 12, 14}}
	for _, size := range []int{1, 2, 5, 9} {
		t.Run(strconv.Itoa(size), func(t *testing.T) {
			trainer, step := begin(t, size, pipeline.CPUReducer{})
			// Submit rank 1 before rank 0 and emit the tail bucket first.
			for rank := len(gradients) - 1; rank >= 0; rank-- {
				for bucket := (len(gradients[rank]) - 1) / size; bucket >= 0; bucket-- {
					offset := bucket * size
					submit(t, step, rank, bucket, gradients[rank][offset:min(offset+size, 5)])
				}
			}
			if err := step.Wait(); err != nil {
				t.Fatal(err)
			}
			got := trainer.Snapshot()
			if want := []float32{7, 4, 2, 0, -2}; got.Version != 1 || !slices.Equal(got.Weights, want) {
				t.Fatalf("got %+v, want policy version 1 with weights %v", got, want)
			}
		})
	}
}

func TestRolloutsReadPreviousPolicyWhileFirstBucketReduces(t *testing.T) {
	started := make(chan []float32, 2)
	release := make(chan struct{})
	reducer := reducerFunc(func(ctx context.Context, ranks [][]float32) ([]float32, error) {
		started <- slices.Clone(ranks[0])
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-release:
			return (pipeline.CPUReducer{}).Sum(ctx, ranks)
		}
	})
	trainer, step := begin(t, 3, reducer)
	submit(t, step, 1, 1, []float32{12, 14})
	first := []float32{2, 4, 6}
	submit(t, step, 0, 0, first)
	first[0] = 99
	submit(t, step, 1, 0, []float32{4, 8, 10})

	select {
	case got := <-started:
		if !slices.Equal(got, []float32{2, 4, 6}) {
			t.Fatalf("first collective received %v", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first collective waited for the missing tail gradient")
	}
	read := make(chan pipeline.Snapshot, 1)
	go func() { read <- trainer.Snapshot() }()
	select {
	case old := <-read:
		if old.Version != 0 || !slices.Equal(old.Weights, []float32{10, 10, 10, 10, 10}) {
			t.Fatalf("rollout saw a partial update: %+v", old)
		}
		old.Weights[0] = 99
	case <-time.After(2 * time.Second):
		t.Fatal("rollout blocked on the training collective")
	}
	submit(t, step, 0, 1, []float32{8, 10})
	close(release)
	if err := step.Wait(); err != nil {
		t.Fatal(err)
	}
	if got := trainer.Snapshot(); got.Version != 1 || !slices.Equal(got.Weights, []float32{7, 4, 2, 0, -2}) {
		t.Fatalf("unexpected policy %+v", got)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	next, err := trainer.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := next.Submit(0, 0, 0, []float32{1, 1, 1}); !errors.Is(err, pipeline.ErrStalePolicy) {
		t.Fatalf("expected stale policy rejection, got %v", err)
	}
}

func TestReductionFailureDoesNotPublishPartialUpdate(t *testing.T) {
	failure := errors.New("injected collective error")
	reducer := reducerFunc(func(ctx context.Context, ranks [][]float32) ([]float32, error) {
		if len(ranks[0]) == 2 {
			return nil, failure
		}
		return (pipeline.CPUReducer{}).Sum(ctx, ranks)
	})
	trainer, step := begin(t, 3, reducer)
	for rank := 0; rank < 2; rank++ {
		submit(t, step, rank, 0, []float32{1, 2, 3})
		submit(t, step, rank, 1, []float32{4, 5})
	}
	if err := step.Wait(); !errors.Is(err, failure) {
		t.Fatalf("got %v, want %v", err, failure)
	}
	if got := trainer.Snapshot(); got.Version != 0 || !slices.Equal(got.Weights, []float32{10, 10, 10, 10, 10}) {
		t.Fatalf("failed step published %+v", got)
	}
	if err := step.Submit(0, 0, 0, []float32{1, 2, 3}); !errors.Is(err, pipeline.ErrStepClosed) {
		t.Fatalf("completed step accepted a submission: %v", err)
	}
}

func TestMissingRankCanBeCanceledAndRetried(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	trainer, err := pipeline.NewTrainer([]float32{10}, 2, 1, 1, pipeline.CPUReducer{})
	if err != nil {
		t.Fatal(err)
	}
	step, err := trainer.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	submit(t, step, 0, 0, []float32{2})
	if err := step.Submit(0, 0, 0, []float32{2}); err == nil {
		t.Fatal("accepted a duplicate rank")
	}
	if _, err := trainer.Begin(ctx); !errors.Is(err, pipeline.ErrStepActive) {
		t.Fatalf("expected active step error, got %v", err)
	}
	cancel()
	if err := step.Wait(); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want cancellation", err)
	}
	retry, err := trainer.Begin(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	submit(t, retry, 0, 0, []float32{2})
	submit(t, retry, 1, 0, []float32{4})
	if err := retry.Wait(); err != nil {
		t.Fatal(err)
	}
	if got := trainer.Snapshot(); got.Version != 1 || got.Weights[0] != 7 {
		t.Fatalf("unexpected policy after retry: %+v", got)
	}
}

func begin(t *testing.T, size int, reducer pipeline.Reducer) (*pipeline.Trainer, *pipeline.Step) {
	t.Helper()
	trainer, err := pipeline.NewTrainer([]float32{10, 10, 10, 10, 10}, 2, size, 1, reducer)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	t.Cleanup(cancel)
	step, err := trainer.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	return trainer, step
}

func submit(t *testing.T, step *pipeline.Step, rank, bucket int, gradient []float32) {
	t.Helper()
	if err := step.Submit(step.Version(), rank, bucket, gradient); err != nil {
		t.Fatal(err)
	}
}
