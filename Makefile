# ─────────────────────────────────────────────────────────────────────────────
#  Makefile — jetson-qwen-2.5-VL developer shortcuts
# ─────────────────────────────────────────────────────────────────────────────
# serve-7b/serve-3b's env vars are hand-kept in sync with configs/models.yaml
# (the actual source of truth the benchmark/validate scripts read) - these
# targets exist for manual interactive smoke tests (curl, scripts/*.py
# against an already-running container), not for the benchmark scripts
# themselves, which start/stop their own container via VlmCoordinator.
.PHONY: help serve-7b serve-3b stop benchmark benchmark-3b benchmark-streaming validate-gqa validate-textvqa test clean clean-docker

COMPOSE := docker compose

help:           ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}; {printf "  \033[36m%-28s\033[0m %s\n", $$1, $$2}'

# ── Serving (manual smoke tests) ────────────────────────────────────────────
serve-7b:       ## Start vLLM serving Qwen2.5-VL-7B-Instruct-AWQ in the foreground
	MODEL=Qwen/Qwen2.5-VL-7B-Instruct-AWQ GPU_MEMORY_UTILIZATION=0.6 MAX_MODEL_LEN=4096 $(COMPOSE) up vllm

serve-3b:       ## Start vLLM serving Qwen2.5-VL-3B-Instruct-AWQ in the foreground
	MODEL=Qwen/Qwen2.5-VL-3B-Instruct-AWQ GPU_MEMORY_UTILIZATION=0.6 MAX_MODEL_LEN=4096 $(COMPOSE) up vllm

stop:           ## Stop the container
	$(COMPOSE) down

# ── Benchmarking / validation (each starts+stops its own container) ────────
benchmark:      ## Latency/cold-start/thermal/power for the 7b-awq variant
	uv run python scripts/benchmark.py --model-config 7b-awq --results-json output/benchmark_7b_awq.json

benchmark-3b:   ## Same, for the 3b-awq variant
	uv run python scripts/benchmark.py --model-config 3b-awq --results-json output/benchmark_3b_awq.json

benchmark-streaming: ## TTFT/tokens-per-sec for the 7b-awq variant
	uv run python scripts/benchmark_streaming.py --model-config 7b-awq --results-json output/streaming_7b_awq.json

validate-gqa:   ## GQA accuracy for the 7b-awq variant (LIMIT=100)
	uv run python scripts/validate_gqa.py --model-config 7b-awq $(if $(LIMIT),--limit $(LIMIT),) \
	  --results-json output/gqa_7b_awq.json

validate-textvqa: ## TextVQA accuracy for the 7b-awq variant (LIMIT=100) - needs data staged, see README
	uv run python scripts/validate_textvqa.py --model-config 7b-awq $(if $(LIMIT),--limit $(LIMIT),) \
	  --results-json output/textvqa_7b_awq.json

# ── Dev ───────────────────────────────────────────────────────────────────
test:           ## Run the unit test suite (no Docker/GPU needed)
	uv run pytest tests/ -q

# ── Housekeeping ──────────────────────────────────────────────────────────
clean:          ## Remove __pycache__, .pyc
	find . -name '__pycache__' -exec rm -rf {} + 2>/dev/null; true
	find . -name '*.pyc' -delete 2>/dev/null; true

clean-docker:   ## Stop and remove any lingering vllm-vlm container
	docker stop vllm-vlm 2>/dev/null; true
