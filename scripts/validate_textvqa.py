#!/usr/bin/env python3
"""TextVQA accuracy validation for a Qwen2.5-VL variant.

**Data not staged on this device yet, as of this script's creation** - see
the "Dataset staging" note below and in README.md. Only an LLaVA-eval
question/OCR-hint jsonl (llava_textvqa_val_v051_ocr.jsonl) and one other
model's own predictions (answers/llava-v1.5-13b.jsonl - NOT ground truth,
easy to mistake for it) exist under /opt/datasets/VLM/textvqa. Neither the
images nor the official ground-truth annotation file are present. This
script is written against the *official* TextVQA format so it's ready the
moment that's fixed, but it will refuse to run (clear error, not a wrong
number) until then.

Dataset staging: download `TextVQA_0.5.1_val.json` (official annotations,
10 human answers per question) and `train_val_images.zip` from
https://textvqa.org/dataset/ (or the mirrored `facebook/textvqa` dataset on
Hugging Face), then place them so:
  - answers file -> /opt/datasets/VLM/textvqa/TextVQA_0.5.1_val.json
  - images       -> /opt/datasets/VLM/textvqa/train_images/<image_id>.jpg

Scoring: the standard VQA accuracy metric (Antol et al., also used by
TextVQA's own eval) - each question has 10 human answers; for a predicted
answer, accuracy is averaged over the 10 leave-one-out 9-answer subsets as
min(#humans in that subset who gave this exact answer / 3, 1). This is a
softer, human-agreement-aware metric than GQA's plain exact-match (see
scripts/validate_gqa.py) - appropriate here since TextVQA's OCR-derived
answers are far more prone to legitimate near-duplicate phrasing
("coca cola" vs "coca-cola") than GQA's short categorical answers.

Usage:
    uv run python scripts/validate_textvqa.py --model-config 7b-awq --limit 100
    uv run python scripts/validate_textvqa.py --model-config 3b-awq --limit 100 --results-json output/textvqa_3b_awq.json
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

_TEXTVQA_ROOT = Path("/opt/datasets/VLM/textvqa")
_ANNOTATIONS_JSON = _TEXTVQA_ROOT / "TextVQA_0.5.1_val.json"
_IMAGES_DIR = _TEXTVQA_ROOT / "train_images"

_PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."

_CONTRACTIONS_STRIP = re.compile(r"[^\w\s]")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", default="7b-awq", help="key into configs/models.yaml")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="override configs/models.yaml")
    p.add_argument("--max-model-len", type=int, default=None, help="override configs/models.yaml")
    p.add_argument("--max-tokens", type=int, default=16, help="TextVQA answers are short phrases")
    p.add_argument("--limit", type=int, default=None, help="Only score the first N questions")
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--results-json", default=None)
    add_target_args(p)
    return p.parse_args()


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = _CONTRACTIONS_STRIP.sub("", text)
    text = _ARTICLES.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _vqa_accuracy(predicted: str, human_answers: list[str]) -> float:
    """Standard VQA accuracy: average over the 10 leave-one-out 9-answer
    subsets of min(#matches / 3, 1). See module docstring."""
    pred = _normalize(predicted)
    normalized = [_normalize(a) for a in human_answers]
    accs = []
    for i in range(len(normalized)):
        others = normalized[:i] + normalized[i + 1:]
        matches = sum(1 for a in others if a == pred)
        accs.append(min(matches / 3.0, 1.0))
    return sum(accs) / len(accs) if accs else 0.0


def main():
    args = parse_args()

    if not _ANNOTATIONS_JSON.exists() or not _IMAGES_DIR.exists():
        raise SystemExit(
            f"TextVQA not staged under {_TEXTVQA_ROOT} - expected {_ANNOTATIONS_JSON.name} and "
            f"{_IMAGES_DIR.name}/. Download from https://textvqa.org/dataset/ - see this script's "
            "module docstring / README.md's Dataset staging section for exact paths. "
            "(Note: answers/llava-v1.5-13b.jsonl already present there is another model's "
            "predictions, not ground truth - don't substitute it.)"
        )

    variant = load_model_config(args.model_config)
    gpu_memory_utilization = args.gpu_memory_utilization or variant["gpu_memory_utilization"]
    max_model_len = args.max_model_len or variant["max_model_len"]

    annotations = json.loads(_ANNOTATIONS_JSON.read_text())["data"]
    if args.limit:
        annotations = annotations[: args.limit]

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

        total_acc = 0.0
        n_scored = 0
        t0 = time.perf_counter()
        for i, q in enumerate(annotations):
            image_path = _IMAGES_DIR / f"{q['image_id']}.jpg"
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue

            prompt = q["question"] + _PROMPT_SUFFIX
            try:
                answer = call_vlm(coordinator, prompt, frame, max_tokens=args.max_tokens)
            except Exception as exc:  # noqa: BLE001 - one bad request must not kill the whole run
                print(f"  [{i + 1}/{len(annotations)}] request failed: {exc}", flush=True)
                continue

            acc = _vqa_accuracy(answer, q["answers"])
            total_acc += acc
            n_scored += 1
            if (i + 1) % 20 == 0 or (i + 1) == len(annotations):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{i + 1}/{len(annotations)}] running VQA accuracy: "
                    f"{100 * total_acc / n_scored:.1f}% - {elapsed:.1f}s elapsed",
                    flush=True,
                )

        row = {
            "model_config": args.model_config,
            "model": variant["model"],
            "dataset": "TextVQA val (official TextVQA_0.5.1_val.json)",
            "n_questions": len(annotations),
            "n_scored": n_scored,
            "vqa_accuracy": (total_acc / n_scored) if n_scored else None,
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
