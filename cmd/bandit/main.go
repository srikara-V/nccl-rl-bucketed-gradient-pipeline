// The bandit demo trains a policy with independent Bernoulli logits, one per context.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"time"

	pipeline "github.com/srikara-V/nccl-rl-pipeline"
)

var targets = []bool{true, false, true, false, true, false, true, false}

const (
	learners          = 2
	samplesPerContext = 64
)

type trajectory struct {
	version uint64
	actions [][]bool
}

func main() {
	bucketSize := flag.Int("bucket", 2, "maximum number of logits per gradient bucket")
	steps := flag.Int("steps", 40, "number of SGD steps")
	flag.Parse()
	if *steps < 1 || *bucketSize < 1 {
		log.Fatal("steps and bucket must be positive")
	}
	bucketed, err := train(*steps, *bucketSize)
	if err != nil {
		log.Fatal(err)
	}
	flat, err := train(*steps, len(targets))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("policy v%d | expected reward %.3f -> %.3f | flat update matches: %t\n",
		bucketed.Version, 0.5, reward(bucketed.Weights), slices.Equal(bucketed.Weights, flat.Weights))
	if !slices.Equal(bucketed.Weights, flat.Weights) {
		log.Fatal("bucketed and flat updates diverged")
	}
}

func train(steps, bucketSize int) (pipeline.Snapshot, error) {
	trainer, err := pipeline.NewTrainer(make([]float32, len(targets)), learners, bucketSize, 0.5, pipeline.CPUReducer{})
	if err != nil {
		return pipeline.Snapshot{}, err
	}
	for range steps {
		if err := trainStep(trainer, bucketSize); err != nil {
			return pipeline.Snapshot{}, err
		}
	}
	return trainer.Snapshot(), nil
}

func trainStep(trainer *pipeline.Trainer, bucketSize int) error {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	policy := trainer.Snapshot()
	step, err := trainer.Begin(ctx)
	if err != nil {
		return err
	}
	var workers sync.WaitGroup
	results := make(chan error, learners)
	for rank := range learners {
		rollouts := make(chan trajectory, 1)
		workers.Add(2)
		go func() {
			defer workers.Done()
			rollouts <- sample(policy, rank)
		}()
		go func() {
			defer workers.Done()
			if err := learn(step, policy, rank, bucketSize, <-rollouts); err != nil {
				results <- err
				cancel()
			}
		}()
	}
	workers.Wait()
	close(results)
	stepErr := step.Wait()
	for err := range results {
		return err
	}
	return stepErr
}

func sample(p pipeline.Snapshot, actor int) trajectory {
	random := rand.New(rand.NewPCG(p.Version, uint64(actor)))
	out := trajectory{version: p.Version, actions: make([][]bool, len(p.Weights))}
	for i, logit := range p.Weights {
		pTrue := sigmoid(logit)
		out.actions[i] = make([]bool, samplesPerContext)
		for j := range out.actions[i] {
			out.actions[i][j] = random.Float64() < pTrue
		}
	}
	return out
}

func learn(step *pipeline.Step, p pipeline.Snapshot, rank, size int, rollouts trajectory) error {
	for offset, bucket := 0, 0; offset < len(p.Weights); bucket++ {
		count := min(size, len(p.Weights)-offset)
		gradient := make([]float32, count)
		for j := range gradient {
			i := offset + j
			pTrue := sigmoid(p.Weights[i])
			for _, action := range rollouts.actions[i] {
				if action == targets[i] {
					// For reward 1, the gradient of -log P(action) is P(true) - action.
					derivative := pTrue
					if action {
						derivative--
					}
					gradient[j] += float32(derivative / samplesPerContext)
				}
			}
		}
		if err := step.Submit(rollouts.version, rank, bucket, gradient); err != nil {
			return err
		}
		offset += count
	}
	return nil
}

func sigmoid(logit float32) float64 {
	return 1 / (1 + math.Exp(-float64(logit)))
}

func reward(weights []float32) float64 {
	var total float64
	for i, weight := range weights {
		pTrue := sigmoid(weight)
		if targets[i] {
			total += pTrue
		} else {
			total += 1 - pTrue
		}
	}
	return total / float64(len(weights))
}
