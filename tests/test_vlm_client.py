"""Unit tests for vlm_client.call_vlm()'s request/response shape. Mocks
urllib.request.urlopen (no real Docker/GPU needed) - mirrors
test_vlm_coordinator.py's convention of mocking the network-touching piece
specifically.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vlm_client import call_vlm  # noqa: E402


def _fake_coordinator():
    coordinator = MagicMock()
    coordinator.model = "fake/model"
    coordinator.base_url = "http://127.0.0.1:8000"
    return coordinator


def _fake_response(answer_text: str):
    body = {"choices": [{"message": {"content": answer_text}}]}
    resp = MagicMock()
    resp.read.return_value = json.dumps(body).encode("utf-8")
    resp.__enter__.return_value = resp
    return resp


def _fake_frame():
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_call_vlm_returns_the_answer_text():
    with patch("vlm_client.urllib.request.urlopen", return_value=_fake_response("a red square")) as mock_urlopen:
        answer = call_vlm(_fake_coordinator(), "what do you see?", _fake_frame())

    assert answer == "a red square"
    mock_urlopen.assert_called_once()


def test_call_vlm_sends_model_prompt_and_base64_image():
    coordinator = _fake_coordinator()
    with patch("vlm_client.urllib.request.urlopen", return_value=_fake_response("ok")) as mock_urlopen:
        call_vlm(coordinator, "describe this", _fake_frame(), max_tokens=64)

    req = mock_urlopen.call_args[0][0]
    assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
    payload = json.loads(req.data)
    assert payload["model"] == "fake/model"
    assert payload["max_tokens"] == 64
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "describe this"}
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_call_vlm_raises_on_encode_failure():
    with patch("vlm_client.cv2.imencode", return_value=(False, None)):
        try:
            call_vlm(_fake_coordinator(), "what do you see?", _fake_frame())
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "JPEG-encode" in str(exc)
