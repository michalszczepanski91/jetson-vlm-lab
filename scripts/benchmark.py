#!/usr/bin/env python3
"""End-to-end wall latency/cold-start/thermal/power for a Qwen2.5-VL variant
via vLLM, through benchmarks/harness.py (see that module's docstring for
what it measures and why - a copy of embedded-ai-chain's Phase 2a harness).

Fixed test input: one real image + one fixed prompt, non-streaming. Not a
token-throughput or accuracy measurement - see scripts/benchmark_streaming.py
(tokens/sec, TTFT) and scripts/validate_gqa.py / scripts/validate_textvqa.py
(accuracy) for those.

setup_fn starts the vLLM container and waits for /health - this *is* cold
start here. teardown_fn stops the container. Prefix caching disabled
(--no-enable-prefix-caching, vLLM's default reuses KV cache for repeated
identical prompts, which would make later reps of one exact fixed
(image, prompt) pair look artificially fast in a way a real varied
conversation wouldn't) - the measured number reflects cold-prefill cost on
every rep.

rss_mb is not meaningful for this candidate: the model lives inside the
container, so this script's own process RSS is just an HTTP client's
footprint, not the model's memory footprint (system_ram_mb from tegrastats
is the real number, same as every embedded-ai-chain Phase 2 candidate on
this unified-memory hardware).

Usage:
    uv run python scripts/benchmark.py --model-config 7b-awq
    uv run python scripts/benchmark.py --model-config 3b-awq --runs 30 --results-json output/benchmark_3b_awq.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from harness import run_benchmark  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model_config import load_model_config  # noqa: E402
from vlm_client import call_vlm  # noqa: E402
from vlm_coordinator import add_target_args, build_coordinator  # noqa: E402

_DEFAULT_IMAGE = "/opt/datasets/VLM/gqa/images/1000.jpg"
_DEFAULT_PROMPT = "Describe what you see in this image in one sentence."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", default="7b-awq", help="key into configs/models.yaml")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="override configs/models.yaml")
    p.add_argument("--max-model-len", type=int, default=None, help="override configs/models.yaml")
    p.add_argument(
        "--enable-prefix-caching", action="store_true", default=False,
        help="off by default for this benchmark - see module docstring",
    )
    p.add_argument("--image", default=_DEFAULT_IMAGE)
    p.add_argument("--prompt", default=_DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--label", default=None)
    p.add_argument("--warmup-min", type=int, default=3)
    p.add_argument("--warmup-max", type=int, default=10)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--results-json", default=None)
    add_target_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    import cv2

    variant = load_model_config(args.model_config)
    gpu_memory_utilization = args.gpu_memory_utilization or variant["gpu_memory_utilization"]
    max_model_len = args.max_model_len or variant["max_model_len"]

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read {args.image}")

    coordinator = build_coordinator(
        args,
        variant,
        ready_timeout=args.ready_timeout,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=args.enable_prefix_caching,
        extra_args=variant.get("extra_args"),
    )

    def setup():
        coordinator.start()
        if not coordinator.wait_ready():
            raise TimeoutError("vLLM container did not become ready")
        return coordinator

    def work(_coordinator):
        call_vlm(_coordinator, args.prompt, frame, max_tokens=args.max_tokens)

    def teardown(_coordinator):
        coordinator.stop()

    extra_metadata = {
        "model_config": args.model_config,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "image": args.image,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "target": args.target,
        "rss_mb_caveat": "not meaningful - model runs inside the vLLM container, "
        "this process is just an HTTP client.",
    }
    if args.target == "remote":
        extra_metadata["remote_host"] = args.remote_host
        extra_metadata["remote_port"] = args.remote_port
        extra_metadata["cold_start_caveat"] = (
            "not meaningful - RemoteVlmCoordinator.start() is a no-op, the server "
            "was already running before this script started; cold_start_ms below "
            "measures nothing"
        )
        extra_metadata["tegrastats_caveat"] = (
            "system_ram_mb/power_mw/thermal_c/nvpmodel_mode/jetson_clocks_locked "
            "below describe the machine running THIS script, not the remote "
            "inference server actually doing the work - meaningless for judging "
            "the server's real thermal/power/memory behavior"
        )
        extra_metadata["prefix_caching_caveat"] = (
            "--enable-prefix-caching is not applied for --target remote - "
            "RemoteVlmCoordinator doesn't own the server's startup args, so this "
            "repeated identical (image, prompt) benchmark may be measuring "
            "cache-hit latency rather than the cold-prefill cost the local-target "
            "case gets by passing --no-enable-prefix-caching. Not directly "
            "comparable to a platform: orin row measured with prefix caching "
            "explicitly off unless this is controlled for - see docs/TODO.md"
        )

    run_benchmark(
        setup,
        work,
        teardown,
        label=args.label or f"qwen2.5_vl_{args.model_config}",
        model=variant["model"],
        precision=variant["precision"],
        warmup_min=args.warmup_min,
        warmup_max=args.warmup_max,
        runs=args.runs,
        results_json=args.results_json,
        extra_metadata=extra_metadata,
    )


if __name__ == "__main__":
    main()
