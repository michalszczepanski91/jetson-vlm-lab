# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VLM (vision-language model) selection lab for NVIDIA Jetson boards (Orin, Thor) - tests
multiple model families/precisions/backends (see `docs/promotion-contract.md`) served via
vLLM, not one fixed model. Originally scaffolded around Qwen2.5-VL alone (hence the
`jetson-qwen-2.5-VL` GitHub repo name, not yet renamed there - see README) before
broadening to also cover Qwen3-VL. Sibling project to
`jetson-yolov8-trt`/`jetson-whisper-trt`/`jetson-piper`/`jetson-chatterbox`, pulled into
`embedded-ai-chain` as a `third_party/` git submodule. Evaluated there as the on-demand
VLM tier: YOLO (always-on) -> NanoOWL (cheap open-vocab) -> **whatever wins here**
(on-demand, gated - only for questions the cheap tiers structurally can't answer: colors,
reading text, identification).

## Common Commands

```bash
make serve-7b / make serve-3b       # Start vLLM serving a variant in the foreground
make benchmark / make benchmark-3b  # Latency/cold-start/thermal/power (benchmarks/harness.py)
make benchmark-streaming            # TTFT / tokens-per-sec
make validate-gqa LIMIT=100         # GQA accuracy (exact-match)
make validate-textvqa LIMIT=100     # TextVQA accuracy (VQA-accuracy metric) - needs data staged, see README
make test                           # Unit tests, no Docker/GPU needed
```

## Architecture

**Split deliberately narrow**: this repo holds only the two pieces with zero
dependency on `embedded-ai-chain`'s own modules:

- `src/vlm_coordinator.py` - Docker container lifecycle (start/stop, `/health` poll).
  Moved here verbatim from `embedded-ai-chain/src/vlm_coordinator.py` unchanged - it
  never imported anything from that repo's `scene_state`/`telemetry` in the first
  place.
- `src/vlm_client.py` - `call_vlm(coordinator, prompt, frame, max_tokens)`, the
  blocking (image, prompt) -> answer HTTP round trip against vLLM's
  OpenAI-compatible `/v1/chat/completions`. Same shape as what
  `embedded-ai-chain`'s `VlmProducer._call_vlm` does internally.
- `src/model_config.py` - loads a named variant (`7b-awq`, `3b-awq`, ...) from
  `configs/models.yaml`, the single place new sizes/quantizations get registered.

**Correction (found 2026-08-05, while renaming this repo)**: `src/vlm_coordinator.py`
here is **not actually imported** by `embedded-ai-chain`'s `VlmProducer` despite an
earlier version of this doc claiming so - `embedded-ai-chain/src/vlm_producer.py` does
`from vlm_coordinator import VlmCoordinator` against its own local copy in that repo's
own `src/`, the same way `benchmarks/harness.py` here is a hand-maintained copy of
`embedded-ai-chain`'s, not an import (see that module's own docstring). Keep this repo's
`vlm_coordinator.py`/`vlm_client.py` in sync with the parent's by hand if either changes
in a way worth having in both - there's no automated sync, and no live import wiring
either, contrary to what this file previously said.

**What stays in `embedded-ai-chain` and does NOT move here**: `vlm_session.py`
(idle-timeout lifecycle policy tied to the live dialogue loop) and `vlm_producer.py`
(the `scene_state`-writing, non-blocking wrapper). Those are integration code for
a specific project's architecture, not reusable across contexts the way
`vlm_coordinator.py`/`vlm_client.py` are.

**No custom Dockerfile**: unlike `jetson-chatterbox` (which builds its own image
because Chatterbox needs an exact `torch`/`torchaudio` pin no prebuilt tag matches),
this repo runs NVIDIA's own prebuilt `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin`
image as-is via `docker-compose.yml` - there's no bespoke build step for the model
server itself, only for the lifecycle/client code around it.

**`benchmarks/harness.py` is a hand-maintained copy**, not an import, of
`embedded-ai-chain/benchmarks/harness.py` - see that file's own docstring. This repo
is meant to `git clone` and run standalone; reaching back into the parent repo's
modules would break that. If the parent's harness gains a fix worth having here,
port it by hand - there's no automated sync mechanism.

## Memory constraints (critical)

This device has ~30GB unified memory (verified via `free -h`, not the 64GB some
older `embedded-ai-chain` docs assumed). `--gpu-memory-utilization` **must** be
passed explicitly and conservatively - vLLM's own default (0.9) tries to reserve
~26GB at container startup alone and fails outright on this hardware. `0.6` is the
value proven to work for `7b-awq` (Qwen2.5-VL-7B-Instruct-AWQ: weights ~6.6GB,
`--gpu-memory-utilization 0.6` -> ~8.8GB KV cache, ~21GB steady-state system RAM,
verified end-to-end). `3b-awq` inherits `0.6` as an untested starting guess in
`configs/models.yaml` - re-tune if it fails to start or the KV cache ends up
unreasonably small, since a smaller model leaves more headroom that a fixed
utilization *fraction* doesn't automatically exploit.

The VLM container cannot comfortably coexist with `embedded-ai-chain`'s full
pipeline (YOLO + STT container + TTS) running at the same time at this
utilization - confirmed via a real OOM (`ValueError: Free memory on device cuda:0
... is less than desired GPU memory utilization`) when another heavy process
(a separate TTS candidate's own container) was left running alongside it. Always
check `free -h` / `docker ps` for other GPU-heavy containers before starting this
one for a real benchmark run, not just before a demo.

## Promotion contract

See `docs/promotion-contract.md` for how a candidate evaluated here (model x
precision x backend x platform) is allowed to become the VLM `embedded-ai-chain`
actually runs: the integration contract it must meet (OpenAI-compatible HTTP,
already satisfied by both `VlmCoordinator` and `RemoteVlmCoordinator`), the
scorecard every candidate is measured against, and where the decision gets
recorded. `configs/models.yaml` rows now require `backend` and `platform` fields
per that doc's §2.

See `docs/TODO.md` for the phased action list toward actually running that
contract for real (remote-target support is the current blocker — every script
here can only start/stop a local Docker container, none can point at Thor's
already-running server yet).

## Current State

`7b-awq` benchmarked for real in `embedded-ai-chain` prior to this repo's creation
(cold start ~270s, p50 latency 1129ms, GQA accuracy 47.5%) - see that project's
`docs/benchmarks.md`/`docs/TODO.md` decision log for the full numbers, not yet
copied into this repo's own `output/`. `3b-awq` and TextVQA validation are both new,
not yet run for real as of this repo's creation.
