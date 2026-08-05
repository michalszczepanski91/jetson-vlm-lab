# VLM promotion contract

Defines how a candidate (model x precision x backend x platform) evaluated in this
repo becomes the VLM `embedded-ai-chain` actually runs, and what a "no clean winner"
outcome means. Written down explicitly because this repo is expected to widen beyond
Qwen2.5-VL over time (other model families, other backends, other platforms) and
"how does a winner get adopted" needs to survive that widening without renegotiation
each time.

## 1. Integration contract (already implemented - do not reinvent)

A candidate is integration-ready the moment it's served behind an OpenAI-compatible
HTTP endpoint:

- `GET /health` -> 200 once ready
- `GET /v1/models`
- `POST /v1/chat/completions`, accepting an image + text multimodal message

`embedded-ai-chain/src/vlm_coordinator.py` already has two implementations of the
duck-typed coordinator interface this needs (`base_url`, `model`, `start()`,
`wait_ready(timeout)`, `stop(timeout)`): `VlmCoordinator` (local Docker container)
and `RemoteVlmCoordinator` (an already-running server on another machine - currently
a Jetson Thor). Moving the VLM from local Orin to remote Thor (2026-08-04) required
*zero* changes to `VlmProducer`, `VlmSession`, or the orchestrator's `ask_vlm` tool -
that's the existence proof this contract holds, not a design aspiration.

**Consequence for this repo**: any vLLM-served candidate (any HF model vLLM
supports - Qwen2.5-VL, Qwen3-VL once available, Phi-3.5-Vision, ...) already fits,
regardless of quantization. A TensorRT-LLM-served candidate fits too, *if* stood up
via `trtllm-serve` (TensorRT-LLM's own OpenAI-compatible server) - no new coordinator
class needed. Only a backend that cannot speak this REST shape at all would force a
change to `vlm_coordinator.py` - that's `embedded-ai-chain`'s call to make, not
something to work around from this repo.

## 2. Candidate registry (`configs/models.yaml`)

Each row declares:

- `model` - HF repo id or local path
- `precision` - human-readable (e.g. "AWQ int4 (weights), bf16 activations")
- `backend` - `vllm` | `tensorrt-llm` (extend only when a backend is actually tried)
- `platform` - `orin` | `thor` (extend only when a platform is actually tried)
- `gpu_memory_utilization` / other backend-specific serving args
- `extra_args` - optional list of extra flags passed straight to `vllm serve`
  (e.g. `["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"]`) for
  anything `VlmCoordinator`'s constructor has no dedicated parameter for, so adding
  a new serving flag to try doesn't require a new coordinator parameter each time
- `notes`

Existing Orin rows stay even though the VLM no longer runs on Orin by default in
production - they're historical measurements, not stale config (append-only, same
convention as `embedded-ai-chain/docs/TODO.md`'s decision log).

### 2a. Choosing how to get int8 (2026-08-05)

No int8 checkpoint search turned up an option that was both trustworthy provenance
and vLLM-compatible for either Qwen2.5-VL or Qwen3-VL: results were OpenVINO-format
(wrong runtime), or third-party HF uploads - several of which were "abliterated" /
"uncensored" / "Heretic" fine-tunes, not appropriate anywhere near this project.
Chosen instead: point a registry row at the *official* fp16 checkpoint and add
`--quantization bitsandbytes --load-format bitsandbytes` to `extra_args`, so vLLM
quantizes the official weights itself at load time - same method, same model
identity, for both families, no third-party weights involved. Real finding (2026-08-05): this path is currently blocked on **both** platforms -
`ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin` ships `bitsandbytes==0.48.0.dev0`
and `...latest-jetson-thor` ships `bitsandbytes==0.48.0` (a full release, but
still short), both below what this vLLM version's bitsandbytes loader requires
(`>=0.48.1`) - confirmed independently on each platform, not assumed from one to
the other, since the two images could plausibly have differed. See those rows'
notes in `configs/models.yaml`. Not yet attempted: upgrading bitsandbytes
in-image; aarch64/Jetson wheel availability for the newer version is
unconfirmed.

## 3. Scorecard

Every candidate is measured on the same axes before it's eligible to be proposed as
a winner - this mirrors the existing Qwen-vs-Phi comparison in `embedded-ai-chain`'s
`docs/benchmarks.md`, which is the precedent this formalizes, not a new invention:

| Axis | Source |
|---|---|
| Cold start | `benchmarks/harness.py` |
| Latency p50/p95/p99 (never mean) | `benchmarks/harness.py` |
| TTFT p50, steady tokens/sec | `make benchmark-streaming` |
| GQA accuracy (exact match) | `make validate-gqa` |
| TextVQA accuracy (VQA-accuracy metric) | `make validate-textvqa` |
| KV-cache headroom at the tuned `gpu_memory_utilization` | vLLM startup log / harness |
| Qualitative spot-check | same fixed question/image set across every candidate |

Every number must record which `platform` it was measured on and whether it was
standalone or under the same co-resident load the real pipeline puts on that
machine - an unqualified number is not a valid result (same rule
`embedded-ai-chain/docs/TODO.md` applies to its own latency numbers).

## 4. Declaring a winner

A candidate is proposed as *the* VLM only when:

1. It's been measured on every axis above, on the platform it would actually run on
   in production (currently Thor).
2. The comparison is written up in this repo (README's "Current State" section or a
   dedicated benchmarks doc), the same way the Qwen-vs-Phi comparison was.
3. A pointer/decision-log row is added to `embedded-ai-chain/docs/TODO.md`, same
   shape as the existing 2026-07-31 (Qwen vs Phi) and 2026-08-04
   (`RemoteVlmCoordinator`) rows - this repo does not become the source of truth for
   what ships; the parent repo's decision log still is.

**"No clean winner" is a legitimate outcome, not a failed process** - it already
happened once (Qwen vs Phi, 2026-07-31: Qwen faster and more consistent, Phi more
accurate on GQA, deferred pending real orchestrator usage signal). When it happens
again, record what specifically would break the tie rather than picking arbitrarily.

## 5. What does not belong in this repo

- `vlm_session.py` (idle-timeout policy) and `vlm_producer.py` (scene-state
  integration) stay in `embedded-ai-chain` - integration code tied to its specific
  architecture, not something a candidate swap should touch.
- Anything that reaches back into `embedded-ai-chain`'s own modules - this repo
  clones and runs standalone (see README's "Why this is a separate repo").
