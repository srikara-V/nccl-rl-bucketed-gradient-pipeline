//go:build linux && cgo && nccl

package nccl_test

import (
	"context"
	"os"
	"slices"
	"testing"

	pipeline "github.com/srikara-V/nccl-rl-pipeline"
	"github.com/srikara-V/nccl-rl-pipeline/nccl"
)

func TestTwoGPUBucketedStep(t *testing.T) {
	if os.Getenv("NCCL_TEST_GPUS") != "2" {
		t.Skip("set NCCL_TEST_GPUS=2 with two visible CUDA devices")
	}
	reducer, err := nccl.New([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(reducer.Close)
	for _, backend := range []pipeline.Reducer{pipeline.CPUReducer{}, reducer} {
		trainer, err := pipeline.NewTrainer([]float32{10, 10, 10}, 2, 2, 0.5, backend)
		if err != nil {
			t.Fatal(err)
		}
		step, err := trainer.Begin(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		for rank := 0; rank < 2; rank++ {
			v := float32(rank+1) * 2
			if err := step.Submit(0, rank, 1, []float32{v + 4}); err != nil {
				t.Fatal(err)
			}
			if err := step.Submit(0, rank, 0, []float32{v, v + 2}); err != nil {
				t.Fatal(err)
			}
		}
		if err := step.Wait(); err != nil {
			t.Fatal(err)
		}
		if got := trainer.Snapshot(); got.Version != 1 || !slices.Equal(got.Weights, []float32{8.5, 7.5, 6.5}) {
			t.Fatalf("%T: unexpected policy %+v", backend, got)
		}
	}
}
