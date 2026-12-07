"""Train a downloadable language model on sampled arithmetic answers."""

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from peft import LoraConfig, TaskType, get_peft_model
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODELS = {
    "smollm2": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "qwen2.5": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
    ),
}
LETTERS = "ABCD"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="smollm2")
    parser.add_argument("--output", type=Path, required=True, help="new directory for metrics and adapter")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--prompts", type=int, default=8, help="prompts per learner per step")
    parser.add_argument("--samples", type=int, default=8, help="sampled answers per prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--bucket-kib", type=int, default=512, help="DDP bucket cap, or 0 for one flat bucket")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--nvtx", action="store_true", help="mark backward passes for Nsight Systems")
    args = parser.parse_args()
    if args.steps < 3 or args.prompts < 1 or args.samples < 2:
        parser.error("need at least 3 steps, 1 prompt per step, and 2 samples per prompt")
    if args.bucket_kib < 0 or args.cpu_threads < 1 or args.seed < 0:
        parser.error("bucket size and seed must be nonnegative and CPU threads must be positive")
    if any(not math.isfinite(value) or value <= 0 for value in (args.lr, args.temperature)):
        parser.error("learning rate and temperature must be finite and positive")
    return args


def make_data(tokenizer, seed):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(20) for b in range(a, 20)]
    rng.shuffle(pairs)
    examples = []
    for a, b in pairs:
        answer = a + b
        distractors = [n for n in range(max(0, answer - 4), answer + 5) if n != answer]
        options = [answer, *rng.sample(distractors, 3)]
        rng.shuffle(options)
        choices = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
        chat = [{
            "role": "user",
            "content": f"What is {a} + {b}? Reply with the letter only.\n{choices}",
        }]
        ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        examples.append((ids, options.index(answer)))
    return examples[40:], examples[:40]


def make_batch(tokenizer, examples, device):
    ids, targets = zip(*examples)
    inputs = tokenizer.pad({"input_ids": list(ids)}, return_tensors="pt").to(device)
    return inputs, torch.tensor(targets, device=device)


def action_log_probs(model, inputs, action_ids, temperature):
    # Left padding places every next-token prediction at the final position.
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return (logits.index_select(-1, action_ids).float() / temperature).log_softmax(dim=-1)


@torch.inference_mode()
def evaluate(model, tokenizer, examples, action_ids, temperature, device):
    correct = 0
    reward = 0.0
    for offset in range(0, len(examples), 8):
        inputs, targets = make_batch(tokenizer, examples[offset:offset + 8], device)
        log_probs = action_log_probs(model, inputs, action_ids, temperature)
        correct += (log_probs.argmax(dim=-1) == targets).sum().item()
        reward += log_probs.gather(1, targets[:, None]).exp().sum().item()
    return {"accuracy": correct / len(examples), "expected_reward": reward / len(examples)}


class BucketTiming:
    def __init__(self):
        self.starts = []
        self.sizes = []


def timed_allreduce(timing, bucket: dist.GradBucket):
    timing.starts.append(perf_counter())
    timing.sizes.append(bucket.buffer().nbytes)
    return allreduce_hook(dist.group.WORLD, bucket)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(args, device, world_size, rank, backend):
    model_id, revision = MODELS[args.model]
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != len(LETTERS):
        raise ValueError("answer letters must be distinct single tokens")
    action_ids = torch.tensor([ids[0] for ids in tokens], device=device)
    training, held_out = make_data(tokenizer, args.seed)

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, use_safetensors=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], revision=revision,
    )).to(device)
    # Keep the sampled policy deterministic given its weights and sampling seed.
    model.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    gradient_bytes = sum(p.nbytes for p in trainable)
    bucket_kib = args.bucket_kib or math.ceil(gradient_bytes / 1024)
    timing = BucketTiming()
    learner = model
    if world_size > 1:
        learner = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            bucket_cap_mb=bucket_kib / 1024, broadcast_buffers=False,
        )
        learner.register_comm_hook(timing, timed_allreduce)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    prompt_rng = random.Random(args.seed + rank)
    action_rng = torch.Generator(device=device).manual_seed(args.seed + rank)
    metrics_path = args.output / "metrics.jsonl"

    def log(event, **values):
        line = json.dumps({"event": event, **values}, allow_nan=False)
        print(line, flush=True)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        log("config", **{k: v for k, v in vars(args).items() if k != "output"},
            model_id=model_id, revision=revision, backend=backend, world_size=world_size,
            torch_version=torch.__version__, device_type=device.type,
            cuda_device=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            cuda_version=torch.version.cuda,
            nccl_version=torch.cuda.nccl.version() if backend == "nccl" else None,
            effective_bucket_kib=bucket_kib,
            trainable_parameters=sum(p.numel() for p in trainable), gradient_bytes=gradient_bytes)
        before = evaluate(model, tokenizer, held_out, action_ids, args.temperature, device)
        log("held_out", policy_version=0, **before)
    if world_size > 1:
        dist.barrier()

    measured = []
    for version in range(args.steps):
        timing.starts.clear()
        timing.sizes.clear()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        inputs, targets = make_batch(tokenizer, prompt_rng.choices(training, k=args.prompts), device)
        log_probs = action_log_probs(learner, inputs, action_ids, args.temperature)
        actions = torch.multinomial(
            log_probs.detach().exp(), args.samples, replacement=True, generator=action_rng,
        )
        rewards = (actions == targets[:, None]).float()
        # The baseline for each rollout uses only the other samples from its prompt.
        baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (args.samples - 1)
        loss = -(log_probs.gather(1, actions) * (rewards - baseline)).mean()
        synchronize(device)
        backward_start = perf_counter()
        backward_range = torch.cuda.nvtx.range("rl_backward") if args.nvtx else nullcontext()
        with backward_range:
            loss.backward()
        optimizer.step()
        synchronize(device)
        end = perf_counter()

        reward = rewards.mean()
        if world_size > 1:
            dist.all_reduce(reward)
            reward /= world_size
        if rank == 0:
            row = {
                "rollout_policy_version": version,
                "policy_version": version + 1,
                "warmup": version < 2,
                "rollout_ms": (backward_start - start) * 1000,
                "step_ms": (end - start) * 1000,
                "sample_reward": reward.item(),
                "bucket_bytes": timing.sizes.copy(),
                "first_bucket_ms": (timing.starts[0] - backward_start) * 1000 if timing.starts else None,
                "first_to_last_bucket_ms": (timing.starts[-1] - timing.starts[0]) * 1000 if timing.starts else None,
            }
            log("step", **row)
            if not row["warmup"]:
                measured.append(row)

    if rank == 0:
        after = evaluate(model, tokenizer, held_out, action_ids, args.temperature, device)
        log("held_out", policy_version=args.steps, **after)
        model.save_pretrained(args.output / "adapter", save_embedding_layers=False)
        tokenizer.save_pretrained(args.output / "adapter")
        rollouts = sorted(row["rollout_ms"] for row in measured)
        log("summary", measured_steps=len(measured),
            step_p50_ms=median(row["step_ms"] for row in measured),
            rollout_p95_ms=rollouts[math.ceil(0.95 * len(rollouts)) - 1],
            observed_bucket_counts=sorted({len(row["bucket_bytes"]) for row in measured}),
            held_out_reward_change=after["expected_reward"] - before["expected_reward"])


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = args.device
    if device_type == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if args.nvtx and device_type != "cuda":
        raise SystemExit("--nvtx requires CUDA")
    if device_type == "cuda":
        if local_rank >= torch.cuda.device_count():
            raise SystemExit("each CUDA learner rank requires a visible GPU")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise SystemExit("CUDA learners require BF16 support")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(args.cpu_threads)

    backend = "none"
    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        if backend == "nccl" and not dist.is_nccl_available():
            raise SystemExit("distributed CUDA requires a PyTorch build with NCCL")
        dist.init_process_group(backend, device_id=device if device.type == "cuda" else None)
    try:
        train(args, device, world_size, rank, backend)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
