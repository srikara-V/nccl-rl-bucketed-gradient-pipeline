"""Compare matching flat and bucketed LLM RL runs."""

import argparse
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open


def read_run(directory):
    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    config, *_, summary = rows
    if config["event"] != "config" or summary["event"] != "summary":
        raise ValueError(f"incomplete run in {directory}")
    steps = {row["policy_version"]: row for row in rows if row["event"] == "step"}
    held_out = {row["policy_version"]: row for row in rows if row["event"] == "held_out"}
    if sorted(steps) != list(range(1, config["steps"] + 1)) or set(held_out) != {0, config["steps"]}:
        raise ValueError(f"missing training or evaluation records in {directory}")
    return config, steps, held_out, summary


def max_adapter_difference(flat, bucketed):
    filename = Path("adapter", "adapter_model.safetensors")
    with safe_open(flat / filename, framework="pt") as a, safe_open(bucketed / filename, framework="pt") as b:
        if a.keys() != b.keys():
            raise ValueError("adapters contain different parameter names")
        return max((a.get_tensor(key) - b.get_tensor(key)).abs().max().item() for key in a.keys())


def compare(flat, bucketed):
    flat_config, flat_steps, flat_eval, flat_summary = read_run(flat)
    bucket_config, bucket_steps, bucket_eval, bucket_summary = read_run(bucketed)
    if any(config["backend"] != "nccl" or config["world_size"] < 2
           for config in (flat_config, bucket_config)):
        raise ValueError("performance comparison requires NCCL on at least two CUDA learner ranks")
    if flat_config.get("nvtx") or bucket_config.get("nvtx"):
        raise ValueError("use unprofiled runs for the performance comparison")
    knobs = {"bucket_kib", "effective_bucket_kib"}
    differences = sorted(
        key for key in (flat_config.keys() | bucket_config.keys()) - knobs
        if flat_config.get(key) != bucket_config.get(key)
    )
    if differences:
        raise ValueError(f"run settings differ: {', '.join(differences)}")
    if flat_config["bucket_kib"] != 0 or bucket_config["bucket_kib"] <= 0:
        raise ValueError("pass the run with --bucket-kib 0 first, followed by the smaller-cap run")

    for version, flat_step in flat_steps.items():
        if flat_step["warmup"]:
            continue
        flat_sizes = flat_step["bucket_bytes"]
        bucket_sizes = bucket_steps[version]["bucket_bytes"]
        if len(flat_sizes) != 1 or len(bucket_sizes) <= 1:
            raise ValueError(f"policy v{version} did not observe one flat bucket and multiple smaller buckets")
        if sum(flat_sizes) != sum(bucket_sizes) or sum(flat_sizes) != flat_config["gradient_bytes"]:
            raise ValueError(f"policy v{version} reduced unexpected gradient bytes")

    last = flat_config["steps"]
    result = {
        "backend": flat_config["backend"],
        "max_step_reward_difference": max(
            abs(row["sample_reward"] - bucket_steps[version]["sample_reward"])
            for version, row in flat_steps.items()
        ),
        "max_final_adapter_parameter_difference": max_adapter_difference(flat, bucketed),
    }
    for label, steps, evaluation, summary in (
        ("flat", flat_steps, flat_eval, flat_summary),
        ("bucketed", bucket_steps, bucket_eval, bucket_summary),
    ):
        result[label] = {
            **{key: value for key, value in summary.items() if key != "event"},
            "first_bucket_p50_ms": median(
                row["first_bucket_ms"] for row in steps.values() if not row["warmup"]
            ),
            "first_to_last_bucket_p50_ms": median(
                row["first_to_last_bucket_ms"] for row in steps.values() if not row["warmup"]
            ),
            "initial_expected_reward": evaluation[0]["expected_reward"],
            "final_expected_reward": evaluation[last]["expected_reward"],
            "final_accuracy": evaluation[last]["accuracy"],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flat", type=Path)
    parser.add_argument("bucketed", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.flat, args.bucketed), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
