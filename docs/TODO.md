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
- [ ] Not yet run for real against actual Thor hardware — everything above is
      unit-tested (mocked `urlopen`/`Popen`) but no real `--target remote` request
      has hit a real server yet. That real run is what Gate B actually requires

**GATE B** — one real run of each script against Thor's already-running server
succeeds end-to-end (not just unit-tested). **Not yet met** — code is in place,
real-hardware verification is the remaining item.

## Phase C — Real Thor scorecard for the current model

- [ ] Run the full scorecard (§3 of the promotion contract) for `7b-awq` on
      `platform: thor`: cold-start-equivalent, latency p50/p95/p99, TTFT/tokens-per-sec,
      GQA, TextVQA, KV-cache headroom
- [ ] Add the resulting `configs/models.yaml` row (`backend: vllm`, `platform: thor`)
      and output files under `output/`
- [ ] Write up the Orin-vs-Thor delta for the *same* model/quant — this isolates the
      platform effect before any new model/backend is introduced, giving a clean
      baseline for judging future candidates

**GATE C** — current production model has a real, complete scorecard on its actual
production platform. (Today it has neither — the Orin numbers are for a
configuration nothing runs anymore, and Thor has no formal scorecard, only the
ad-hoc 2.11s/3.16s spot checks from the migration itself.)

## Phase D — Model/backend survey (research, no code yet)

- [ ] Does a Qwen3-VL (or "3.5") release exist yet, and does vLLM on Jetson support
      it? If not released, this stays a placeholder, not a registry row
- [ ] Is there a working TensorRT-LLM `trtllm-serve` path on Jetson Orin/Thor
      (prebuilt image, the way `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin` exists
      for vLLM)? If `trtllm-serve` genuinely speaks the same OpenAI-compatible API,
      no new coordinator class is needed at all (see promotion contract §1) — confirm
      this before assuming backend-pluggability work is required
- [ ] Re-confirm Phi-3.5-Vision is still worth carrying forward as a candidate on
      Thor, given the existing "no clean winner" Orin-era comparison (accuracy vs.
      consistency tradeoff) — or record that the tradeoff resolved differently under
      Thor's larger KV cache

**GATE D** — a short, dated list of what's actually testable right now vs. still
unreleased/unsupported, so Phase E doesn't chase unavailable models.

## Phase E — Add and run real candidates

- [ ] For each candidate confirmed testable in Phase D: add a `configs/models.yaml`
      row (`backend`/`platform` set per §2), run the full scorecard on Thor
- [ ] Keep the qualitative spot-check question/image set fixed across all candidates
      (per promotion contract §3 — same questions, not hand-picked per model)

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

- **Repo rename / scope broadening beyond Qwen2.5-VL** — revisit once Phase D/E
  actually adds a second model family for real, not before (see the earlier
  discussion in `embedded-ai-chain`'s memory of this project — don't design for
  hypothetical future requirements)
- **A declarative multi-machine launch config** (pick network+platform, one script
  brings everything up) — `embedded-ai-chain/docs/TODO.md`'s 2026-08-04 decision log
  already judged this premature for a 2-machine, 1-remote-component reality; revisit
  together with that project's own "embedded platform zoo" goal, not from this repo
  in isolation
