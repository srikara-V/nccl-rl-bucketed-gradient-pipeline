# NCCL RL Pipeline

A Go prototype for starting gradient communication during backpropagation and running RL rollout inference independently of learner collectives. The trainer streams ready gradient buckets through a learner-only all-reduce and publishes a versioned policy once the entire optimizer step succeeds.

## Run it

Requires Go 1.23 or later. The reference backend and demo run on CPU with no dependencies beyond Go.

```sh
go test -race ./...
go run ./cmd/bandit -steps 40 -bucket 2
```

The demo trains a contextual bandit with REINFORCE. Two rollout workers sample actions from a pinned policy, and two learners compute and submit gradient buckets. It repeats training with a single flat gradient buffer using the same random seeds and checks that the final weights match.

## How it works

1. Learners submit contiguous gradient buckets as they become available. Submissions can arrive out of order, including across ranks.
2. The scheduler launches bucket zero as soon as all learner ranks submit it. It then reduces later buckets in index order. A missing earlier bucket holds back later ones, even when those later buckets are ready. This preserves a deterministic launch order and gives producers a predictable order to target.
3. The reducer sums corresponding elements across learners. The trainer divides by the learner count and applies SGD to a private copy of the weights. This assumes equal-sized minibatches and one gradient vector for the same base policy.
4. Rollout workers grab a consistent copy of the latest committed policy without waiting for a collective. Trajectories carry their policy version. The demo uses a strict on-policy gate, so a trajectory sampled from an older version cannot be silently reused in a newer step.
5. After the last successful reduction, the trainer publishes the new policy in one atomic operation. Cancellation or reducer failure before publication preserves the prior version.

A flat all-reduce and a sequence of bucket all-reduces communicate the same number of gradient elements. Bucketing changes *when* communication can start. It adds launches and can expose head-of-line blocking, so bucket size and order matter. This is scheduling above NCCL's existing all-reduce API. Every learner rank still participates in every bucket. Rollout workers are outside the learner communicator. [NCCL collective semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

## What the tests demonstrate

| Test | Evidence |
| --- | --- |
| Bucketed versus flat update | One-element buckets, a partial tail, and a single bucket all produce the same expected SGD weights across two ranks. |
| Early collective and independent rollout reads | An instrumented reducer enters bucket zero before the final bucket has arrived. A rollout reads the previous policy while that collective is deliberately blocked. |
| Publication and version safety | Late-bucket failure leaves the old policy intact. A stale rollout version and duplicate rank submissions are rejected. |
| Missing learner | Cancellation releases a step waiting for a rank, and a retry can commit on the same trainer. |
| Two-GPU integration | An opt-in test runs the same bucketed step on the CPU reference and on two NCCL ranks and checks the resulting weights. |

## Linux and NCCL

The optional cgo backend initializes a learner communicator with `ncclCommInitAll`, reuses one device buffer and CUDA stream per rank, and uses grouped `ncclAllReduce` calls from a single host thread. Rank 0 returns the host-side sum for the Go optimizer. [NCCL group-call requirements](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)

On Linux, install CUDA and NCCL development headers and shared libraries and expose two GPUs. Adjust the following paths for your installation. The example assumes NCCL is installed in the system include and library paths.

```sh
CGO_ENABLED=1 \
CGO_CFLAGS="-I/usr/local/cuda/include" \
CGO_LDFLAGS="-L/usr/local/cuda/lib64" \
LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
CUDA_VISIBLE_DEVICES=0,1 NCCL_TEST_GPUS=2 \
go test -tags nccl -run TestTwoGPUBucketedStep -v -timeout 2m ./nccl
```

The native path is single-process, single-node, and uses host-staged FP32 gradients. An in-flight blocking CUDA/NCCL call can outlive cancellation. The Go scheduler observes cancellation before launching the next bucket and before publishing a policy. CPU tests establish scheduling and correctness properties. GPU compilation, GPU correctness, and distributed throughput remain unverified.

## Iteration 1 · CPU bucket profiling

Run the bucket-size sweep on the CPU reference backend:

```sh
go test -run '^$' -bench '^BenchmarkGradientBuckets$' -count=5 .
```

Each run uses two concurrent learner ranks producing the same 65,536 gradient elements per rank. The sweep compares one flat buffer with buckets of 16,384, 4,096, and 1,024 elements.

| Metric | Interpretation |
| --- | --- |
| `ns/op` | Average elapsed time per training step, including gradient production, submission, reduction, and policy publication. |
| `first-reduce-lead-ns/op` | Average signed lead of the first reducer call relative to the last rank finishing gradient production. Positive values indicate an early start. |
| `early-reduce-%` | Percentage of steps where the first reducer call began before all gradients were ready. |

Use the repeated runs to see how CPU scheduling and submission overhead affect the measurements. A follow-up GPU experiment can use device-resident gradients and a CUDA trace to measure collective overlap, step time, and rollout p95 latency at fixed load.

## Iteration 2 · Language model RL with NCCL

Fine-tune pretrained SmolLM2-135M-Instruct or Qwen2.5-0.5B-Instruct with LoRA and REINFORCE. The model samples multiple-choice arithmetic answers and receives a reward based on whether each answer is correct.

On two CUDA GPUs, PyTorch DDP calls NCCL during backpropagation. The experiment compares one flat gradient all-reduce with smaller device-resident buckets under the same model, prompts, and sampling seeds. It measures when the first reduction is dispatched, how long the learner step takes, and whether the two runs produce the same rewards and adapter weights. The contribution is the controlled comparison of gradient scheduling during language model RL. Both configurations use NCCL's existing all-reduce API.

**Verified on CPU.** In a 30-step SmolLM2 run with two Gloo ranks, one flat bucket and 14 smaller buckets produced identical final adapter weights. Held-out expected reward rose from 25.1% to 27.5% in both runs. Qwen also completed a CPU training smoke test. CUDA and NCCL performance remain unmeasured.

[Experiment setup and two-GPU commands](experiments/llm_rl/README.md)
