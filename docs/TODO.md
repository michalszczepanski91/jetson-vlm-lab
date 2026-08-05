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
      `.gitmodules` had the entry, index didn't) — staged in the parent repo
- [ ] Commit the above in both repos: this repo's doc/config/README changes, then
      the parent repo's `.gitmodules` + gitlink bump to point at that commit
- [ ] Add a `configs/models.yaml` row for what's *actually* running in production
      right now — `Qwen2.5-VL-7B-Instruct-AWQ` served on Thor via
      `embedded-ai-chain`'s `RemoteVlmCoordinator` — currently missing from the
      registry entirely, so the file doesn't reflect reality

**GATE A** — registry matches production reality, both repos' changes committed.

## Phase B — Remote-target support (blocking; nothing in Phase C is measurable without this)

Every script (`benchmark.py`, `benchmark_streaming.py`, `validate_gqa.py`,
`validate_textvqa.py`) hardcodes `from vlm_coordinator import VlmCoordinator` and
constructs it directly — there is no way to point any of them at an
already-running remote server. The promotion contract requires measuring
candidates "on the platform it would actually run on in production" (currently
Thor), so this is a real gap, not a nice-to-have.

- [ ] Add a `RemoteVlmCoordinator` to this repo's `src/vlm_coordinator.py`, mirroring
      `embedded-ai-chain`'s (same duck type: `base_url`, `model`, `start()`,
      `wait_ready()`, `stop()`; `start()`/`stop()` no-ops, `wait_ready()` polls
      `/health`) — do not import it from the parent repo, this repo stays standalone
      (see README's "Why this is a separate repo")
- [ ] Give each script a `--target {local,remote}` flag (or equivalent env var,
      matching `embedded-ai-chain`'s `EMBEDDED_AI_CHAIN_VLM_REMOTE_HOST`/`_PORT`
      convention rather than inventing a new one) that picks which coordinator class
      to construct
- [ ] Decide how "cold start" is reported when `--target remote`: a
      `RemoteVlmCoordinator` doesn't own the server's lifecycle, so there's no
      container start to time. Options: omit the metric for remote runs (mark N/A in
      the scorecard, not zero) or measure "reconnect after idle" as a different,
      explicitly-named metric — don't silently report a meaningless number
- [ ] `Makefile`: new targets (or flag passthrough) for running the existing
      `benchmark`/`benchmark-streaming`/`validate-gqa`/`validate-textvqa` targets
      against Thor

**GATE B** — one real run of each script against Thor's already-running server
succeeds end-to-end (not just unit-tested).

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
