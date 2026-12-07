package pipeline_test

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	pipeline "github.com/srikara-V/nccl-rl-pipeline"
)

func BenchmarkGradientBuckets(b *testing.B) {
	const (
		elements = 64 * 1024
		ranks    = 2
	)

	for _, size := range []int{elements, 16 * 1024, 4 * 1024, 1024} {
		b.Run(fmt.Sprintf("bucket=%d", size), func(b *testing.B) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			var firstReduce time.Time
			cpu := pipeline.CPUReducer{}
			trainer, err := pipeline.NewTrainer(make([]float32, elements), ranks, size, 0.01,
				reducerFunc(func(ctx context.Context, inputs [][]float32) ([]float32, error) {
					if firstReduce.IsZero() {
						firstReduce = time.Now()
					}
					return cpu.Sum(ctx, inputs)
				}))
			if err != nil {
				b.Fatal(err)
			}

			var gradients [ranks][]float32
			for rank := range gradients {
				gradients[rank] = make([]float32, elements)
			}

			var totalLead time.Duration
			var earlySteps int
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				firstReduce = time.Time{}
				step, err := trainer.Begin(ctx)
				if err != nil {
					b.Fatal(err)
				}

				var producers sync.WaitGroup
				var ready [ranks]time.Time
				var submitErrors [ranks]error
				for rank, gradient := range gradients {
					producers.Add(1)
					go func() {
						defer producers.Done()
						for offset := 0; offset < elements; offset += size {
							end := offset + size
							for i := offset; i < end; i++ {
								gradient[i] = float32((i+rank)%17-8) / 8
							}
							if end == elements {
								ready[rank] = time.Now()
							}
							if err := step.Submit(step.Version(), rank, offset/size, gradient[offset:end]); err != nil {
								submitErrors[rank] = err
								cancel()
								return
							}
						}
					}()
				}
				producers.Wait()
				stepErr := step.Wait()
				for rank, err := range submitErrors {
					if err != nil {
						b.Fatalf("rank %d: %v", rank, err)
					}
				}
				if stepErr != nil {
					b.Fatal(stepErr)
				}

				lastReady := ready[0]
				for _, at := range ready[1:] {
					if at.After(lastReady) {
						lastReady = at
					}
				}
				lead := lastReady.Sub(firstReduce)
				totalLead += lead
				if lead > 0 {
					earlySteps++
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(totalLead.Nanoseconds())/float64(b.N), "first-reduce-lead-ns/op")
			b.ReportMetric(100*float64(earlySteps)/float64(b.N), "early-reduce-%")
		})
	}
}
