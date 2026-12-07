# Language model RL with NCCL

This experiment compares NCCL gradient bucket sizes during reinforcement learning on a pretrained language model. It tests whether smaller buckets launch sooner and reduce learner step time while preserving the learning outcome. PyTorch DDP schedules the reductions and calls NCCL on CUDA. This gives the Go scheduler project a device-resident reference workload.

Each learner samples multiple answer letters from the current model for each addition prompt. Exact arithmetic gives each sampled answer a reward of zero or one. REINFORCE with a leave-one-out baseline updates LoRA adapters on the attention projections while the pretrained weights stay frozen. The rollout and update phases are synchronous. An evaluation on 40 held-out operand pairs measures greedy accuracy and the average probability of sampling the correct answer before and after training. The policy chooses among four tokens, so these metrics cover constrained multiple-choice answers.

| `--model` | Checkpoint |
| --- | --- |
| `smollm2` (default) | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| `qwen2.5` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |

The trainer downloads pinned revisions from Hugging Face on first use. Run the following commands from the repository root with Python 3.12. The CUDA experiment needs two visible GPUs with native BF16 support and a CUDA-enabled PyTorch 2.8 build with NCCL.

```sh
python3.12 -m venv .venv-llm-rl
source .venv-llm-rl/bin/activate
python -m pip install -r experiments/llm_rl/requirements.txt
```

### Two-GPU comparison

Run both configurations on the same GPUs. Each launch starts from the same base checkpoint, adapter initialization, prompt seed, and rollout sampling seed. Sweep 64, 512, and 2,048 KiB to see where earlier dispatch offsets the cost of additional launches, and repeat the matched runs with additional seeds. Use a fresh output directory for each run.

```sh
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  experiments/llm_rl/train.py --device cuda --steps 50 --seed 42 \
  --bucket-kib 0 --output runs/llm-rl/smollm2-flat

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  experiments/llm_rl/train.py --device cuda --steps 50 --seed 42 \
  --bucket-kib 512 --output runs/llm-rl/smollm2-bucketed

python experiments/llm_rl/compare.py \
  runs/llm-rl/smollm2-flat runs/llm-rl/smollm2-bucketed
```

The comparison checks that every measured step communicated the same gradient bytes with one bucket in the flat run and multiple buckets in the bucketed run. It reports step and rollout latency, reward differences, and the largest absolute difference between the two saved adapters. DDP can rebuild its buckets during the first iterations, which is why the timing summary excludes two warmup steps.

Each run writes `metrics.jsonl` and a reusable PEFT adapter and tokenizer under `adapter/`. Timing comes from learner rank 0. `rollout_ms` covers prompt batching, forward inference, sampling, and constructing the reward objective. `step_ms` additionally includes backward, gradient reduction, and the optimizer update. Bucket timestamps measure host dispatch. The performance comparator accepts unprofiled NCCL runs only.

### Trace GPU overlap

Collect a separate trace for each bucket configuration on the same GPUs. Nsight Systems traces the learner processes launched by `torchrun`. [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

```sh
mkdir -p runs/llm-rl
for bucket in 0 512; do
  CUDA_VISIBLE_DEVICES=0,1 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --output="runs/llm-rl/trace-${bucket}" \
    torchrun --standalone --nproc-per-node=2 experiments/llm_rl/train.py \
    --device cuda --steps 8 --seed 42 --nvtx --bucket-kib "$bucket" \
    --output "runs/llm-rl/profile-${bucket}" || break
done
```

Open the two `.nsys-rep` reports and inspect GPU stream activity associated with an `rl_backward` range after the first two iterations. Compare when NCCL all-reduce kernels start, how much of their execution coincides with backward compute kernels on the same GPU, and how much collective work remains after the last backward compute kernel. Use the unprofiled runs for step-time comparisons.

### CPU smoke test

The same workload can run in one CPU process without collectives, or across two CPU ranks with Gloo. Use this command to check the training path and adapter output on CPU.

```sh
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29619 \
  experiments/llm_rl/train.py --device cpu --steps 5 --prompts 4 \
  --bucket-kib 64 --output runs/llm-rl/cpu-bucketed
```
