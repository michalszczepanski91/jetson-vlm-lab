"""Unit tests for VlmCoordinator's container lifecycle.

Mocks subprocess.Popen (docker run) and urllib.request.urlopen (the /health
poll) - no real Docker/GPU needed. Mirrors test_stt_coordinator.py's
convention of mocking the process/network-touching pieces specifically. See
src/vlm_coordinator.py's __main__ block for the real-hardware smoke test.
"""

import sys
import time
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vlm_coordinator import VlmCoordinator  # noqa: E402


def _wait_until(predicate, timeout=3.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _fake_proc(returncode=None):
    proc = MagicMock()
    proc.poll.return_value = returncode  # None -> still running
    proc.wait.return_value = 0
    return proc


def test_wait_ready_true_once_health_responds():
    proc = _fake_proc()
    healthy_resp = MagicMock()
    healthy_resp.status = 200
    healthy_resp.__enter__.return_value = healthy_resp

    with patch("vlm_coordinator.subprocess.Popen", return_value=proc), \
         patch("vlm_coordinator.urllib.request.urlopen", return_value=healthy_resp), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model", ready_timeout=3.0)
        coordinator.start()
        assert coordinator.wait_ready(timeout=3.0) is True
        coordinator.stop()


def test_wait_ready_false_on_timeout_if_never_healthy():
    proc = _fake_proc()
    with patch("vlm_coordinator.subprocess.Popen", return_value=proc), \
         patch("vlm_coordinator.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model", ready_timeout=0.3)
        coordinator.start()
        assert coordinator.wait_ready() is False
        coordinator.stop()


def test_container_exit_before_ready_raises_via_wait_ready():
    proc = _fake_proc(returncode=1)  # already exited
    with patch("vlm_coordinator.subprocess.Popen", return_value=proc), \
         patch("vlm_coordinator.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model", ready_timeout=3.0)
        coordinator.start()
        try:
            coordinator.wait_ready()
            assert False, "expected RuntimeError to propagate"
        except RuntimeError as exc:
            assert "exited unexpectedly" in str(exc)
        coordinator.stop()


def test_stop_terminates_process_and_runs_safety_net():
    proc = _fake_proc()
    healthy_resp = MagicMock()
    healthy_resp.status = 200
    healthy_resp.__enter__.return_value = healthy_resp

    with patch("vlm_coordinator.subprocess.Popen", return_value=proc), \
         patch("vlm_coordinator.urllib.request.urlopen", return_value=healthy_resp), \
         patch("vlm_coordinator.subprocess.run") as mock_run:
        coordinator = VlmCoordinator(model="fake/model", ready_timeout=3.0)
        coordinator.start()
        assert coordinator.wait_ready()
        coordinator.stop()

    proc.terminate.assert_called_once()
    mock_run.assert_called_once()  # safety-net docker stop always runs


def test_starting_twice_raises():
    proc = _fake_proc()
    with patch("vlm_coordinator.subprocess.Popen", return_value=proc), \
         patch("vlm_coordinator.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model")
        coordinator.start()
        try:
            coordinator.start()
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
        finally:
            coordinator.stop()


def test_base_url_and_model_properties():
    coordinator = VlmCoordinator(model="fake/model", port=9999)
    assert coordinator.base_url == "http://127.0.0.1:9999"
    assert coordinator.model == "fake/model"


def test_prefix_caching_enabled_by_default_omits_the_flag():
    proc = _fake_proc()
    with patch("vlm_coordinator.subprocess.Popen", return_value=proc) as mock_popen, \
         patch("vlm_coordinator.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model")
        coordinator.start()
        coordinator.stop()

    cmd = mock_popen.call_args[0][0]
    assert "--no-enable-prefix-caching" not in cmd


def test_prefix_caching_disabled_adds_the_flag():
    proc = _fake_proc()
    with patch("vlm_coordinator.subprocess.Popen", return_value=proc) as mock_popen, \
         patch("vlm_coordinator.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")), \
         patch("vlm_coordinator.subprocess.run"):
        coordinator = VlmCoordinator(model="fake/model", enable_prefix_caching=False)
        coordinator.start()
        coordinator.stop()

    cmd = mock_popen.call_args[0][0]
    assert "--no-enable-prefix-caching" in cmd
