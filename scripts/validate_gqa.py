#!/usr/bin/env python3
"""GQA accuracy validation for a Qwen2.5-VL variant.

Ground truth comes from GQA's own official question file
(questions1.2/testdev_balanced_questions.json, keyed by question_id -> a
dict with an "answer" field), not the LLaVA-format jsonl used for the
question text/image path (llava_gqa_testdev_balanced.jsonl has no answer
field at all - it's meant as inference input for LLaVA-toolkit-style eval
pipelines, cross-referenced against the official file for scoring, same as
this script does).

Scoring: exact-match after light normalization (lowercase, strip
punctuation/whitespace) - GQA's answers are short phrases ("no", "left",
"blue"), not open-ended text, so exact match after normalization is the
standard metric for this benchmark.

Usage:
    uv run python scripts/validate_gqa.py --model-config 7b-awq --limit 100
    uv run python scripts/validate_gqa.py --model-config 3b-awq --limit 100 --results-json output/gqa_3b_awq.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model_config import load_model_config  # noqa: E402
from vlm_client import call_vlm  # noqa: E402
from vlm_coordinator import add_target_args, build_coordinator  # noqa: E402

_GQA_ROOT = Path("/opt/datasets/VLM/gqa")
_QUESTIONS_JSONL = _GQA_ROOT / "llava_gqa_testdev_balanced.jsonl"
_ANSWERS_JSON = _GQA_ROOT / "questions1.2" / "testdev_balanced_questions.json"
_IMAGES_DIR = _GQA_ROOT / "images"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", default="7b-awq", help="key into configs/models.yaml")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="override configs/models.yaml")
    p.add_argument("--max-model-len", type=int, default=None, help="override configs/models.yaml")
    p.add_argument("--max-tokens", type=int, default=16, help="GQA answers are short phrases")
    p.add_argument("--limit", type=int, default=None, help="Only score the first N questions")
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--results-json", default=None)
    add_target_args(p)
    return p.parse_args()


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def main():
    args = parse_args()

    if not _QUESTIONS_JSONL.exists() or not _ANSWERS_JSON.exists() or not _IMAGES_DIR.exists():
        raise SystemExit(
            f"GQA not fully staged under {_GQA_ROOT} - expected {_QUESTIONS_JSONL.name}, "
            f"{_ANSWERS_JSON.relative_to(_GQA_ROOT)}, and {_IMAGES_DIR.name}/. See README.md."
        )

    variant = load_model_config(args.model_config)
    gpu_memory_utilization = args.gpu_memory_utilization or variant["gpu_memory_utilization"]
    max_model_len = args.max_model_len or variant["max_model_len"]

    questions = [json.loads(line) for line in _QUESTIONS_JSONL.read_text().splitlines()]
    if args.limit:
        questions = questions[: args.limit]

    answer_key = json.loads(_ANSWERS_JSON.read_text())

    coordinator = build_coordinator(
        args,
        variant,
        ready_timeout=args.ready_timeout,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        extra_args=variant.get("extra_args"),
    )

    if args.target == "remote":
        print(f"Connecting to {variant['model']} at {args.remote_host}:{args.remote_port}...", flush=True)
    else:
        print(f"Starting vLLM container for {variant['model']}...", flush=True)
    coordinator.start()
    try:
        if not coordinator.wait_ready():
            raise TimeoutError("vLLM container did not become ready")

        import cv2

        n_correct = 0
        n_scored = 0
        t0 = time.perf_counter()
        for i, q in enumerate(questions):
            gt = answer_key.get(str(q["question_id"]), {}).get("answer")
            if gt is None:
                continue  # question_id not found in the official file - skip, don't guess

            frame = cv2.imread(str(_IMAGES_DIR / q["image"]))
            if frame is None:
                continue

            prompt = q["text"]  # already phrased as "<question>\nAnswer the question using a single word or phrase."
            try:
                answer = call_vlm(coordinator, prompt, frame, max_tokens=args.max_tokens)
            except Exception as exc:  # noqa: BLE001 - one bad request must not kill the whole run
                print(f"  [{i + 1}/{len(questions)}] request failed: {exc}", flush=True)
                continue

            n_scored += 1
            correct = _normalize(answer) == _normalize(gt)
            n_correct += correct
            if (i + 1) % 20 == 0 or (i + 1) == len(questions):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{i + 1}/{len(questions)}] running accuracy: {n_correct}/{n_scored} "
                    f"({100 * n_correct / n_scored:.1f}%) - {elapsed:.1f}s elapsed",
                    flush=True,
                )

        row = {
            "model_config": args.model_config,
            "model": variant["model"],
            "dataset": "GQA testdev_balanced (LLaVA-eval subset)",
            "n_questions": len(questions),
            "n_scored": n_scored,
            "n_correct": n_correct,
            "accuracy": (n_correct / n_scored) if n_scored else None,
            "target": args.target,
        }
        if args.target == "remote":
            row["remote_host"] = args.remote_host
            row["remote_port"] = args.remote_port
        print(json.dumps(row, indent=2))

        if args.results_json:
            out = Path(args.results_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = json.loads(out.read_text()) if out.exists() else []
            rows.append(row)
            out.write_text(json.dumps(rows, indent=2))
    finally:
        if args.target != "remote":
            print("Stopping vLLM container...", flush=True)
        coordinator.stop()


if __name__ == "__main__":
    main()
