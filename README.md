# jetson-vlm-lab

Vision-language model selection lab for NVIDIA Jetson boards (Orin, and now Thor in
production - see `configs/models.yaml`'s `platform` field). Serves candidates via
vLLM and benchmarks/accuracy-validates them so one can be picked with real numbers,
not a guess - currently comparing Qwen2.5-VL and Qwen3-VL across fp16/int8/AWQ. The
winner is evaluated in `embedded-ai-chain` as that project's on-demand VLM tier (the
"look closely" specialist called in for questions its always-on YOLO perception
can't answer - colors, reading text, identification). See `docs/promotion-contract.md`
for exactly how a candidate here becomes that.

(GitHub repo is still named `jetson-qwen-2.5-VL` as of this writing - a rename to
match is pending, see this repo's git history/CLAUDE.md for the full story of why
the local path and this README already moved ahead of it.)

See `CLAUDE.md` for the full architecture rationale, in particular why this repo
holds only the container-lifecycle/HTTP-client primitives, not the scene-state
integration code. See `docs/promotion-contract.md` for how a candidate evaluated
here (model x precision x backend x platform) becomes the VLM `embedded-ai-chain`
actually runs.

## Quick start

```bash
uv venv && uv pip install -r requirements.txt   # or: pip install -r requirements.txt

make serve-7b                                    # start vLLM serving Qwen2.5-VL-7B-Instruct-AWQ
curl http://localhost:8000/health

make benchmark                                   # latency/cold-start/thermal/power (7b-awq)
make benchmark-3b                                # same, for 3b-awq
make benchmark-streaming                         # TTFT / tokens-per-sec
make validate-gqa LIMIT=100                      # GQA accuracy
make validate-textvqa LIMIT=100                  # TextVQA accuracy - needs data staged, see below
make test                                        # unit tests, no Docker/GPU needed
```

To measure against an already-running remote server (e.g. Thor) instead of
starting a local Docker container, pass `--target remote --remote-host <ip>` to
any `scripts/*.py` directly (no Makefile target - the host is environment-specific,
not something to hardcode):

```bash
uv run python scripts/benchmark.py --model-config 7b-awq-thor --target remote --remote-host <thor-ip>
uv run python scripts/validate_gqa.py --model-config 7b-awq-thor --target remote --remote-host <thor-ip> --limit 100
```

See `docs/promotion-contract.md` §1 for why this needs no new coordinator logic
(`RemoteVlmCoordinator` mirrors `embedded-ai-chain`'s own) and `docs/TODO.md` Phase
B/C for what's still missing before this produces a real scorecard (cold start and
tegrastats-derived numbers are not meaningful for a remote target - each script
flags this in its own output, don't strip those caveats when reporting results).

Every `scripts/*.py` accepts `--model-config <name>` (see `configs/models.yaml` for
the full registry) rather than hardcoding a single model, so adding a new
size/quantization/backend to evaluate means adding a row to that file, not editing
every script. As of 2026-08-05: `7b-awq`/`3b-awq`/`7b-awq-thor` (the original AWQ
int4 candidates), plus `qwen25-vl-7b-fp16`/`qwen3-vl-8b-fp16` (confirmed working)
and `qwen25-vl-7b-int8-bnb`/`qwen3-vl-8b-int8-bnb` (currently blocked - see those
rows' notes).

## Dataset staging

- **GQA**: already staged at `/opt/datasets/VLM/gqa/` on this device (images +
  `questions1.2/testdev_balanced_questions.json` ground truth + the LLaVA-eval
  question jsonl). `scripts/validate_gqa.py` works out of the box.
- **TextVQA**: **not fully staged yet**. Only an LLaVA-eval question/OCR-hint jsonl
  and one other model's own predictions (not ground truth) exist under
  `/opt/datasets/VLM/textvqa/`. Missing: the official annotations
  (`TextVQA_0.5.1_val.json`, 10 human answers per question) and the images. Download
  both from [textvqa.org/dataset](https://textvqa.org/dataset/) and place them at:
  - `/opt/datasets/VLM/textvqa/TextVQA_0.5.1_val.json`
  - `/opt/datasets/VLM/textvqa/train_images/<image_id>.jpg`

  `scripts/validate_textvqa.py` fails fast with this same message if they're missing,
  rather than silently scoring against the wrong file.

## Why this is a separate repo

Mirrors the `third_party/jetson-yolov8-trt` pattern in `embedded-ai-chain`: a
standalone, independently clonable/testable repo for one hardware-adjacent
component, pulled into the parent project as a `third_party/` git submodule.
Unlike `jetson-yolov8-trt` (a bespoke TensorRT export/calibration/build pipeline,
genuinely reusable engineering), what's bespoke here is small - `vlm_coordinator.py`
(Docker container lifecycle, health-check) and `vlm_client.py` (the blocking HTTP
call to vLLM's OpenAI-compatible API) - the model itself is served by NVIDIA's
prebuilt `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin`/`latest-jetson-thor` images,
not something built here. The value of splitting it out is still real: independently
benchmarking model/quantization/dataset combinations without needing the rest of
`embedded-ai-chain`'s perception/dialogue pipeline running at all.

Deliberately standalone, not importing anything from `embedded-ai-chain` (no
`sys.path` reach-back into the parent repo) - `benchmarks/harness.py` here is a
hand-maintained copy of `embedded-ai-chain`'s own, the same way
`jetson-yolov8-trt/scripts/benchmark_engine.py` reimplements its own `percentiles()`
rather than importing the parent's. A fresh clone of this repo should build and run
on its own.

## Watermark / license notice

Qwen2.5-VL and Qwen3-VL: both Apache-2.0 (Qwen team). No watermarking - unlike this
project's TTS candidates (Chatterbox's PerTh), VLM output carries no such marker.

This wrapper: no separate license claimed here (internal eval tooling).
