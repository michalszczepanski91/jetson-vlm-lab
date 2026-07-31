"""Blocking HTTP client for a vLLM OpenAI-compatible chat-completions server
serving a vision-language model (Qwen2.5-VL, or any other VLM vLLM can
serve) - JPEG-encodes a BGR frame, POSTs one non-streaming
`/v1/chat/completions` request, returns the text answer.

Pure request/response, no lifecycle management (see vlm_coordinator.py for
starting/stopping the server itself) and no queue/threading/scene-state
concerns - this is the primitive this repo's own benchmark/validate scripts
call directly, and that embedded-ai-chain's VlmProducer (which wraps this
with a non-blocking submit()/worker-thread/scene_state.write() shape) calls
too, via this repo as a third_party/ submodule. Kept dependency-free
(stdlib + cv2 only) specifically so it has no coupling back to
embedded-ai-chain's own modules - see this repo's README for why.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    import numpy as np

    from vlm_coordinator import VlmCoordinator


def call_vlm(
    coordinator: "VlmCoordinator",
    prompt: str,
    frame: "np.ndarray",
    max_tokens: int = 256,
    timeout: float = 120.0,
) -> str:
    """One blocking (image, prompt) -> answer round trip against
    coordinator's already-running vLLM server. Raises on JPEG-encode
    failure, a non-2xx HTTP response, or a malformed response body -
    callers decide how to handle/retry, this function doesn't swallow
    anything."""
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode frame for VLM request")
    b64 = base64.b64encode(jpeg.tobytes()).decode("ascii")

    payload = {
        "model": coordinator.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{coordinator.base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body["choices"][0]["message"]["content"]
