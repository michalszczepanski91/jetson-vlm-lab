"""Lifecycle owner for the vLLM Jetson container serving a VLM (Qwen2.5-VL or
Phi-3.5-Vision) - Phase 2e's on-demand vision tier from CLAUDE.md's
architecture diagram (YOLO always-on -> NanoOWL cheap open-vocab -> VLM
on-demand).

Modeled on stt_coordinator.py's container start/stop mechanics (kill the
process, then ALWAYS run a safety-net `docker ps --filter ancestor=... |
xargs docker stop` regardless of whether the kill succeeded - `docker run
--rm`'s container isn't reliably stopped otherwise), but simpler in two
ways that matter:

1. Single backend, not switchable at runtime like STT's WhisperTRT<->Parakeet.
   Qwen2.5-VL and Phi-3.5-Vision are both served through the same vLLM
   serving mechanism - swapping which model loads is a constructor argument,
   not a live A/B control needing SttCoordinator's full switch-lock/status
   machinery.
2. Health-checked via vLLM's own `GET /health` over HTTP, not stdout-scraping
   for a magic ready line. vLLM already speaks HTTP + an OpenAI-compatible
   `/v1/chat/completions` API - there's no bespoke socket protocol to invent
   here the way stt_bridge.py's newline-JSON protocol was for WhisperTRT.

**Memory note (see docs/TODO.md's decision log, 2026-07-31)**: this device
has ~30GB unified memory, not the 64GB earlier docs assumed. vLLM's
`--gpu-memory-utilization` default (0.9) is tuned for isolated discrete-GPU
VRAM and would try to reserve ~26GB of a 30GB pool at container startup alone
on this hardware - always pass an explicit, conservative value tuned against
real free memory, never rely on the default here.
"""

from __future__ import annotations

import subprocess
import threading
import time
import urllib.error
import urllib.request

_DEFAULT_IMAGE = "ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin"
_DEFAULT_HF_CACHE = "/opt/hf-cache"


class VlmCoordinator:
    def __init__(
        self,
        model: str,
        port: int = 8000,
        gpu_memory_utilization: float = 0.6,
        max_model_len: int = 4096,
        enable_prefix_caching: bool = True,
        image: str = _DEFAULT_IMAGE,
        hf_cache_dir: str = _DEFAULT_HF_CACHE,
        container_name: str = "vllm-vlm",
        ready_timeout: float = 600.0,  # generous: cold model download + CUDA graph capture
        stop_timeout: float = 15.0,
    ):
        self._model = model
        self._port = port
        self._gpu_memory_utilization = gpu_memory_utilization
        self._max_model_len = max_model_len
        # Off for the Phase 2a benchmark specifically (see
        # scripts/benchmark_qwen_vlm.py's docstring): vLLM's default reuses
        # KV cache for repeated identical prompts, which would make later
        # reps of one fixed (image, prompt) pair look artificially fast in a
        # way a real varied-conversation workload wouldn't. Left on (vLLM's
        # own default) for real pipeline use via VlmProducer, where prompts
        # legitimately vary and the cache reuse is a genuine speedup.
        self._enable_prefix_caching = enable_prefix_caching
        self._image = image
        self._hf_cache_dir = hf_cache_dir
        self._container_name = container_name
        self._ready_timeout = ready_timeout
        self._stop_timeout = stop_timeout

        self._proc: subprocess.Popen | None = None
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self.error: BaseException | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def model(self) -> str:
        return self._model

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("VlmCoordinator already started")
        self._stop_event.clear()
        cmd = [
            "docker", "run", "--name", self._container_name, "--rm",
            "--runtime", "nvidia", "--network", "host", "--ipc", "host",
            "-v", f"{self._hf_cache_dir}:/root/.cache/huggingface",
            "-e", "HF_HOME=/root/.cache/huggingface",
            self._image,
            "/opt/venv/bin/vllm", "serve", self._model,
            "--host", "0.0.0.0", "--port", str(self._port),
            "--gpu-memory-utilization", str(self._gpu_memory_utilization),
            "--max-model-len", str(self._max_model_len),
            "--trust-remote-code",
        ]
        if not self._enable_prefix_caching:
            cmd.append("--no-enable-prefix-caching")
        self._proc = subprocess.Popen(cmd)
        self._poll_thread = threading.Thread(target=self._poll_health, daemon=True, name="vlm-coordinator-health")
        self._poll_thread.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        ready = self._ready_event.wait(timeout=timeout if timeout is not None else self._ready_timeout)
        if self.error is not None:
            raise self.error
        return ready

    def stop(self, timeout: float | None = None) -> None:
        self._stop_event.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=timeout if timeout is not None else self._stop_timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        # Safety net regardless of whether terminate/kill succeeded above -
        # same reasoning as stt_coordinator.py's _stop_whisper_container():
        # `docker run --rm`'s container isn't reliably stopped by signaling
        # the parent process alone, and a stray container holding the GPU
        # blocks the next start.
        subprocess.run(
            ["bash", "-c", f'docker ps -q --filter "name={self._container_name}" | xargs -r docker stop'],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self._proc = None
        self._ready_event.clear()

    def _poll_health(self) -> None:
        try:
            deadline = time.monotonic() + self._ready_timeout
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(
                        f"vLLM container exited unexpectedly (code {self._proc.returncode}) before becoming ready"
                    )
                try:
                    with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                        if resp.status == 200:
                            self._ready_event.set()
                            return
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    pass
                time.sleep(2.0)
        except BaseException as exc:  # noqa: BLE001 - surfaced via .error / wait_ready()
            self.error = exc
            self._ready_event.set()


if __name__ == "__main__":
    # Manual smoke test - real Docker/GPU. Starts the container, waits for
    # /health, prints the model list, then tears down. Ctrl-C to stop early.
    import json
    import sys

    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    coordinator = VlmCoordinator(model=model)
    print(f"Starting vLLM container for {model}...")
    coordinator.start()
    try:
        if coordinator.wait_ready():
            print("Ready. Querying /v1/models...")
            with urllib.request.urlopen(f"{coordinator.base_url}/v1/models", timeout=5) as resp:
                print(json.dumps(json.loads(resp.read()), indent=2))
        else:
            print(f"Not ready within {coordinator._ready_timeout}s")
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping...")
        coordinator.stop()
