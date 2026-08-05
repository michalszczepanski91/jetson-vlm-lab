# TODO — VLM selection lab

Action list for turning this repo into a working multi-candidate VLM selection lab,
per `docs/promotion-contract.md`. Phase-gated like `embedded-ai-chain`'s own
`docs/TODO.md` — don't start a phase until the one before it is checked off, since
each phase's output is what the next one measures against.

## Phase A — Foundations (in progress)

- [x] Promotion contract written (`docs/promotion-contract.md`)
- [x] `configs/models.yaml` schema: `backend`/`platform` required fields, retrofitted
      onto the existing `7b-awq`/`3b-awq` (orin) rows
- [x] `embedded-ai-chain`'s submodule registration fixed (was half-registered:
      `.gitmodules` had the entry, index didn't) — committed in both repos
      (`0d3141c` here, `de4a7d9` in the parent)
- [x] Added a `configs/models.yaml` row (`7b-awq-thor`) for what's *actually*
      running in production — `Qwen2.5-VL-7B-Instruct-AWQ` served on Thor via
      `embedded-ai-chain`'s `RemoteVlmCoordinator`. `gpu_memory_utilization`/
      `max_model_len` deliberately left `null` (unknown, not guessed) since
      Thor's server is launched independently of this repo — fill in once
      confirmed against however it's actually started there
- [ ] Commit this phase's remaining work (Phase B below) once it lands

**GATE A** — registry matches production reality, committed. **Met.**

## Phase B — Remote-target support (blocking; nothing in Phase C is measurable without this)

Every script (`benchmark.py`, `benchmark_streaming.py`, `validate_gqa.py`,
`validate_textvqa.py`) hardcodes `from vlm_coordinator import VlmCoordinator` and
constructs it directly — there is no way to point any of them at an
already-running remote server. The promotion contract requires measuring
candidates "on the platform it would actually run on in production" (currently
Thor), so this is a real gap, not a nice-to-have.

- [x] Added `RemoteVlmCoordinator` to this repo's `src/vlm_coordinator.py`, mirroring
      `embedded-ai-chain`'s (same duck type: `base_url`, `model`, `start()`,
      `wait_ready()`, `stop()`; `start()`/`stop()` no-ops, `wait_ready()` polls
      `/health`) — not imported from the parent repo, this repo stays standalone.
      Also added shared `add_target_args()`/`build_coordinator()` helpers so the
      four scripts don't each hand-duplicate the same flags/dispatch logic
- [x] Every script (`benchmark.py`, `benchmark_streaming.py`, `validate_gqa.py`,
      `validate_textvqa.py`) now takes `--target {local,remote}` plus
      `--remote-host`/`--remote-port` (own flags, not env vars — deliberately not
      reusing `embedded-ai-chain`'s `EMBEDDED_AI_CHAIN_VLM_REMOTE_HOST` convention,
      since these are one-off benchmark invocations, not a persistent pipeline
      process reading its environment at import time)
- [x] Cold start handled: `--target remote` results carry a `cold_start_caveat` in
      `extra_metadata`/the output row stating `cold_start_ms` measures nothing
      (`RemoteVlmCoordinator.start()` is a no-op) — not omitted (the harness always
      produces the field) but explicitly flagged as meaningless, not silently
      reported as if real
- [x] `benchmark.py` also flags `tegrastats_caveat`: power/thermal/RAM/nvpmodel
      numbers describe the machine *running the script*, not the remote inference
      server — a gap only found while wiring this up, not anticipated when Phase B
      was first scoped
- [ ] `Makefile`: **decided not to add remote targets** — the host is
      environment-specific (a LAN IP), hardcoding it into a Makefile target would
      be worse than the one-line commands now documented in README's Quick start.
      Revisit only if a stable, always-reachable hostname for Thor exists later
- [x] Run for real against Thor: `benchmark.py`/`benchmark_streaming.py`/
      `validate_gqa.py` all succeeded end-to-end with `--target remote
      --remote-host 10.8.32.124` against the live production server (`7b-awq-thor`).
      SSH access to Thor also confirmed separately (batch/key auth already works).

**GATE B** — one real run of each script against Thor's already-running server
succeeds end-to-end. **Met, 2026-08-05.**

## Phase C — Real Thor scorecard for the current model

- [x] Full scorecard for `7b-awq-thor` (`platform: thor`), 2026-08-05: latency
      p50/p95/p99 677/681/688ms, TTFT p50 53ms, GQA 51/100 (51.0%). TextVQA still
      blocked (dataset not staged, unrelated to platform). Real methodology caveat
      found while running this: prefix caching can't be disabled on a server this
      repo doesn't own the startup args of, so these latency/TTFT numbers likely
      benefit from cache hits on the repeated fixed (image, prompt) pair - flagged
      in both the script output (`prefix_caching_caveat`) and the registry row's
      notes, not silently reported as directly comparable to the Orin AWQ rows.
- [x] Orin-vs-Thor delta for the same model/quant: Thor p50 677ms vs Orin's
      historical 1129ms (different measurement conditions - not a clean isolated
      platform-only delta given the prefix-caching caveat above, but directionally
      consistent with Thor being the more capable machine).

**GATE C** — met, 2026-08-05, with the prefix-caching caveat noted above as a real
limitation on how directly these numbers can be compared platform-to-platform.

## Phase D — Model/backend survey (research, no code yet)

- [x] Qwen3-VL confirmed real (HF search, 2026-08-05): released Sep-Oct 2025,
      sizes 2B/4B/8B/32B/30B-A3B(MoE)/235B-A22B(MoE). No "Qwen3.5-VL" exists -
      that was this project's own shorthand for Qwen3-VL, not a separate release.
      Closest size match to Qwen2.5-VL-7B-Instruct is Qwen3-VL-8B-Instruct (no 7B
      in the Qwen3-VL line).
- [x] No trustworthy + vLLM-compatible pre-quantized int8 checkpoint exists for
      either family (HF search, 2026-08-05) - see promotion-contract.md §2a for
      the full reasoning and the on-the-fly-bitsandbytes decision it led to.
- [ ] TensorRT-LLM `trtllm-serve` on Jetson Orin/Thor - not yet checked
- [ ] Re-confirm Phi-3.5-Vision as a candidate on Thor - not yet checked

**GATE D** — partially met: the two questions that actually blocked Phase E
(does Qwen3-VL exist, is there a usable int8 checkpoint) are answered. TensorRT-LLM
and Phi-3.5-Vision remain open but didn't block starting Phase E.

## Phase E — Add and run real candidates

- [x] Added 4 new Orin rows: `qwen25-vl-7b-fp16`, `qwen25-vl-7b-int8-bnb`,
      `qwen3-vl-8b-fp16`, `qwen3-vl-8b-int8-bnb` (`configs/models.yaml`)
- [x] Added `extra_args` support to this repo's own `VlmCoordinator` (it never had
      it - only `embedded-ai-chain`'s copy did) so registry rows can pass arbitrary
      `vllm serve` flags (e.g. the bitsandbytes quantization flags) without a new
      constructor parameter per flag
- [x] `qwen25-vl-7b-fp16` on Orin: full scorecard 2026-08-05.
      `gpu_memory_utilization=0.8` OOM'd outright (real vLLM error: only
      21.69/29.98 GiB free at startup); `0.65` works reliably. Cold start 308s,
      latency p50/p95/p99 2945/2954/2954ms, TTFT p50 635ms, ~10.4 tok/s,
      GQA 50/100 (50.0%), peak system RAM ~25.9GB - right at the edge of what
      standalone Orin (no other pipeline components resident) can do at all.
- [x] `qwen3-vl-8b-fp16` on Orin: full scorecard 2026-08-05. `0.65` is flaky for
      this model specifically - one run worked, a later run at the identical
      setting failed on KV cache size (free-memory fluctuation between runs, not
      deterministic); `0.7` confirmed reliably working. Cold start 352s, latency
      p50/p95/p99 4151/5413/6497ms (real, larger spread than the 7B's - not
      investigated further), TTFT p50 453ms, ~11.1 tok/s, GQA 55/100 (55.0%),
      peak system RAM ~26.6GB. No clean winner vs Qwen2.5-VL-7B yet: Qwen3-VL-8B
      has higher GQA and lower TTFT, but a tighter memory margin and higher
      p95/p99 latency spread.
- [ ] `qwen25-vl-7b-int8-bnb` / `qwen3-vl-8b-int8-bnb` on Orin: **BLOCKED** -
      `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin` ships
      `bitsandbytes==0.48.0.dev0`, one release behind what vLLM's bitsandbytes
      loader requires (`>=0.48.1`). See `configs/models.yaml` notes and
      promotion-contract.md §2a. Not yet attempted: in-image upgrade (uncertain -
      aarch64/Jetson wheel availability for the newer version is unconfirmed).
- [x] Same 4 candidates on Thor: both fp16 rows done (`qwen25-vl-7b-fp16-thor`,
      `qwen3-vl-8b-fp16-thor`), via temporary test containers on port 8001
      (production `vllm-vlm-thor` left running throughout, never touched).
      Both int8 rows re-confirmed blocked on Thor's image too, independently
      (see Phase D/promotion-contract.md §2a) - not re-attempted per-model since
      the root cause is the image's bitsandbytes version, not the model.
      GQA accuracy matched Orin's numbers closely on both models (50/50 and
      55/54), a useful sanity check that the harness/scoring is measuring the
      model, not the platform, when it should be.
- [ ] Keep the qualitative spot-check question/image set fixed across all
      candidates (per promotion contract §3 — not yet done, still only latency/
      streaming/GQA numbers so far, no matched-question spot-check)

**Fp16 matrix complete as of 2026-08-05** (Qwen2.5-VL-7B x Qwen3-VL-8B x Orin x
Thor, 4/4 combos): no clean winner yet between the two models - Qwen3-VL-8B has
higher GQA accuracy and lower TTFT on both platforms, but a tighter memory margin
and a larger p95/p99 latency spread than Qwen2.5-VL-7B on both platforms too. int8
is 0/4 (blocked everywhere, same root cause). TextVQA remains blocked for all
candidates (dataset staging gap, unrelated to model/platform/precision).

## Phase F — Declare (or defer) a winner

- [ ] Once every tested candidate has a complete Thor scorecard, either declare a
      winner or explicitly record "no clean winner, deferred + tie-breaker
      condition" per promotion contract §4
- [ ] Write the comparison into this repo (README "Current State" or a dedicated
      benchmarks doc)
- [ ] Add the pointer/decision-log row to `embedded-ai-chain/docs/TODO.md`, same
      shape as the existing 2026-07-31 and 2026-08-04 rows

**GATE F** — a decision (or an explicit, reasoned non-decision) is recorded in both
repos, not just left in this file.

## Deferred / explicitly not doing yet

- **A declarative multi-machine launch config** (pick network+platform, one script
  brings everything up) — `embedded-ai-chain/docs/TODO.md`'s 2026-08-04 decision log
  already judged this premature for a 2-machine, 1-remote-component reality; revisit
  together with that project's own "embedded platform zoo" goal, not from this repo
  in isolation
- **Upgrading bitsandbytes in-image to unblock int8** — real uncertainty (aarch64
  wheel availability), deferred rather than attempted blind; revisit if int8
  numbers turn out to matter for the final decision

## Done, no longer deferred

- **Repo rename** (`jetson-qwen-2.5-VL` -> `jetson-vlm-lab`, local path/`.gitmodules`/
  docs done 2026-08-05; actual GitHub repo rename pending manual action - the
  token used here lacks admin rights on that repo) and **scope broadening beyond
  Qwen2.5-VL** (Qwen3-VL added 2026-08-05, both fp16 confirmed working) - both
  triggered by direct user request, not by this file's own earlier "revisit
  once a second model family is added" condition alone
