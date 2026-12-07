"""Local service capability checks are read-only; concurrent starts share one process."""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

import config
from pipeline import comfy_client


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    path = tmp_path / "comfyui"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(path))

    def no_side_effects(*args, **kwargs):
        pytest.fail("Checking local startup capability must not connect or launch a process")

    monkeypatch.setattr(comfy_client, "reachable", no_side_effects)
    monkeypatch.setattr(comfy_client.subprocess, "Popen", no_side_effects)
    return path


@pytest.mark.parametrize("url", ["http://127.0.0.1:8188", "http://localhost:8190", "http://[::1]:8188"])
def test_local_executable_can_be_started_without_connecting(launcher, monkeypatch, url):
    monkeypatch.setattr(config, "COMFYUI_URL", url)
    assert comfy_client.can_start_local() is True


@pytest.mark.parametrize("url", ["http://10.0.0.5:8188", "https://comfy.example.test", "file:///tmp/comfy", "",
                                  "http://[::1", "http://127.0.0.1:invalid", "http://127.0.0.1:65536",
                                  "http://127.0.0.1:0"])
def test_remote_or_invalid_urls_cannot_start_locally(launcher, monkeypatch, url):
    monkeypatch.setattr(config, "COMFYUI_URL", url)
    assert comfy_client.can_start_local() is False


def test_missing_nonexecutable_or_directory_launchers_cannot_start(launcher, monkeypatch):
    monkeypatch.setattr(config, "COMFYUI_URL", "http://127.0.0.1:8188")
    launcher.chmod(0o644)
    assert comfy_client.can_start_local() is False
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(launcher.parent))
    assert comfy_client.can_start_local() is False
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(launcher.parent / "missing"))
    assert comfy_client.can_start_local() is False
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", "")
    assert comfy_client.can_start_local() is False


def test_concurrent_local_starts_launch_only_one_process(tmp_path, monkeypatch):
    launcher = tmp_path / "comfyui"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(launcher))
    monkeypatch.setattr(config, "COMFYUI_URL", "http://127.0.0.1:8188")
    ready = threading.Event()
    start_together = threading.Barrier(2)
    calls = []
    monkeypatch.setattr(comfy_client, "reachable", ready.is_set)

    def popen(args, **kwargs):
        calls.append(args)
        ready.set()
        return object()  # The next readiness probe succeeds without waiting or polling.

    monkeypatch.setattr(comfy_client.subprocess, "Popen", popen)

    def start():
        start_together.wait(timeout=5)
        return comfy_client.start_local(str(tmp_path / "logs" / "comfyui.log"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: start(), range(2)))
    assert sorted(results) == [False, True]
    assert calls == [[str(launcher), "--port", "8188"]]


def test_explicit_launch_profile_is_forwarded_with_the_configured_port(tmp_path, monkeypatch):
    launcher = tmp_path / "comfyui"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(launcher))
    monkeypatch.setattr(config, "COMFYUI_URL", "http://127.0.0.1:8190")
    ready = threading.Event()
    calls = []
    monkeypatch.setattr(comfy_client, "reachable", ready.is_set)

    def popen(args, **kwargs):
        assert "shell" not in kwargs
        calls.append(args)
        ready.set()
        return object()

    monkeypatch.setattr(comfy_client.subprocess, "Popen", popen)
    assert comfy_client.start_local(str(tmp_path / "logs" / "comfyui.log"),
                                    launch_args=("--enable-dynamic-vram",)) is True
    assert calls == [[str(launcher), "--port", "8190", "--enable-dynamic-vram"]]
    assert comfy_client.start_local(str(tmp_path / "logs" / "comfyui.log"),
                                    launch_args=("--enable-dynamic-vram",)) is False
    assert len(calls) == 1
