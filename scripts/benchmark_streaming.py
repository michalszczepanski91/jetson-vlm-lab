#!/usr/bin/env python3
"""Time-to-first-token and tokens/sec for a Qwen2.5-VL variant, via vLLM's
streaming OpenAI-compatible API.

Separate script from scripts/benchmark.py (which measures one number:
end-to-end wall latency, through benchmarks/harness.py) because
run_benchmark() only times a call, it has no channel for a second per-rep
number - reuses harness.percentiles() (a plain importable function) for the
resulting percentile tables, so TTFT/tokens-per-sec are reported the same
way ("never means") without duplicating that math.

Prefix caching disabled, same reasoning as scripts/benchmark.py's docstring
- a fixed repeated (image, prompt) pair would otherwise get progressively
cheaper across reps in a way a real varied-conversation workload wouldn't.

Usage:
    uv run python scripts/benchmark_streaming.py --model-config 7b-awq
    uv run python scripts/benchmark_streaming.py --model-config 3b-awq --runs 20 --results-json output/streaming_3b_awq.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from harness import percentiles  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model_config import load_model_config  # noqa: E402
from vlm_coordinator import add_target_args, build_coordinator  # noqa: E402

_DEFAULT_IMAGE = "/opt/datasets/VLM/gqa/images/1000.jpg"
_DEFAULT_PROMPT = "Describe what you see in this image in one sentence."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", default="7b-awq", help="key into configs/models.yaml")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="override configs/models.yaml")
    p.add_argument("--max-model-len", type=int, default=None, help="override configs/models.yaml")
    p.add_argument("--image", default=_DEFAULT_IMAGE)
    p.add_argument("--prompt", default=_DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--label", default=None)
    p.add_argument("--results-json", default=None)
    add_target_args(p)
    return p.parse_args()


def _stream_one(base_url: str, model: str, prompt: str, image_b64: str, max_tokens: int) -> dict:
    import urllib.request

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_token_time = None
    n_tokens = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("content"):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                n_tokens += 1
    t_end = time.perf_counter()

    ttft = (first_token_time - t0) if first_token_time else None
    total = t_end - t0
    decode_seconds = (t_end - first_token_time) if first_token_time else None
    tokens_per_sec = (n_tokens / decode_seconds) if decode_seconds and decode_seconds > 0 else None
    return {"ttft_seconds": ttft, "total_seconds": total, "n_tokens": n_tokens, "tokens_per_sec": tokens_per_sec}


def main():
    args = parse_args()
    import base64

    import cv2

    variant = load_model_config(args.model_config)
    gpu_memory_utilization = args.gpu_memory_utilization or variant["gpu_memory_utilization"]
    max_model_len = args.max_model_len or variant["max_model_len"]

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read {args.image}")
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise SystemExit("failed to encode image")
    image_b64 = base64.b64encode(jpeg.tobytes()).decode("ascii")

    coordinator = build_coordinator(
        args,
        variant,
        ready_timeout=args.ready_timeout,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=False,
        extra_args=variant.get("extra_args"),
    )
    print("Connecting to remote server..." if args.target == "remote" else "Starting vLLM container...")
    coordinator.start()
    try:
        if not coordinator.wait_ready():
            raise TimeoutError("vLLM container did not become ready")

        print(f"Running {args.runs} streaming reps...")
        results = []
        for i in range(args.runs):
            result = _stream_one(coordinator.base_url, variant["model"], args.prompt, image_b64, args.max_tokens)
            results.append(result)
            print(f"  [{i + 1}/{args.runs}] ttft={result['ttft_seconds']:.3f}s "
                  f"tokens/s={result['tokens_per_sec']:.1f}" if result["ttft_seconds"] else f"  [{i + 1}] no tokens?")

        ttft_values = [r["ttft_seconds"] for r in results if r["ttft_seconds"] is not None]
        tps_values = [r["tokens_per_sec"] for r in results if r["tokens_per_sec"] is not None]
        row = {
            "label": args.label or f"qwen2.5_vl_{args.model_config}_streaming",
            "model_config": args.model_config,
            "model": variant["model"],
            "n_runs": len(results),
            "ttft_seconds": percentiles(ttft_values),
            "tokens_per_sec": percentiles(tps_values),
            "image": args.image,
            "prompt": args.prompt,
            "max_tokens": args.max_tokens,
            "target": args.target,
        }
        if args.target == "remote":
            row["remote_host"] = args.remote_host
            row["remote_port"] = args.remote_port
            row["prefix_caching_caveat"] = (
                "prefix caching cannot be disabled for --target remote (no control "
                "over the already-running server's startup args) - a large gap "
                "between ttft p50 and p95/p99 here is consistent with most reps "
                "hitting a cached prefix and one or more missing it, not real "
                "steady-state variance. Not directly comparable to a local-target "
                "run, which disables prefix caching explicitly"
            )
        print(json.dumps(row, indent=2))

        if args.results_json:
            out = Path(args.results_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = json.loads(out.read_text()) if out.exists() else []
            rows.append(row)
            out.write_text(json.dumps(rows, indent=2))
    finally:
        if args.target != "remote":
            print("Stopping vLLM container...")
        coordinator.stop()


if __name__ == "__main__":
    main()
