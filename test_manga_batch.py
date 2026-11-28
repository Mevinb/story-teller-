import io
import threading
import time

import pytest
from PIL import Image

from pipeline import comfy_client, manga, manga_batch, manga_comfy
from test_manga import Model, scene


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 96), (90, 90, 90)).save(buffer, "PNG")
    return buffer.getvalue()


class AutoComfy:
    """Finishes every queued prompt on the next poll; ``errors`` fail the first prompts."""

    def __init__(self, errors=()):
        self.queued, self.errors, self.started = [], list(errors), 0
        self.gate = threading.Event()
        self.gate.set()

    def start_local(self, log_path):
        self.started += 1
        return False

    def options(self):
        return {"checkpoints": ["NoobAI-XL-v1.1.safetensors"], "loras": [], "nodes": []}

    def upload_image(self, filename, data):
        return filename

    def queue_prompt(self, workflow):
        self.queued.append(workflow)
        return f"id-{len(self.queued)}"

    def queue_ids(self):
        return set(), set() if self.gate.is_set() else {f"id-{i + 1}" for i in range(len(self.queued))}

    def history(self, prompt_id):
        if not self.gate.is_set():
            return None
        index = int(prompt_id.split("-")[1])
        if index <= len(self.errors):
            return {"status": {"status_str": "error", "messages": [["execution_error", {"exception_message": self.errors[index - 1]}]]}}
        return {"status": {"status_str": "success"}, "outputs": {"1": {"images": [{"filename": f"{prompt_id}.png", "type": "output"}]}}}

    def fetch(self, image):
        return png()


def chapters(tmp_path):
    (tmp_path / "chapters").mkdir()
    texts = {n: f"# Chapter {n}\n\nScene one of chapter {n}." for n in (1, 2)}
    for n, text in texts.items():
        (tmp_path / "chapters" / f"chapter_{n:03d}.md").write_text(text)
    (tmp_path / "state.json").write_text('{"characters": {"Maya": {}}}')
    return texts


def wait_for(project_dir, statuses=("done", "stopped", "failed")):
    for _ in range(400):
        state = manga_batch.status(project_dir)
        if state["status"] in statuses:
            return state
        time.sleep(0.02)
    raise AssertionError(f"batch stuck: {manga_batch.status(project_dir)}")


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(manga_batch, "POLL_SECONDS", 0.01)


def test_batch_storyboards_renders_letters_every_chapter_then_resumes_as_done(tmp_path):
    texts = chapters(tmp_path)
    directory = str(tmp_path)
    manga.generate(directory, texts[1], Model(scene()))
    storyboarded = []

    def storyboard(number, text):
        storyboarded.append(number)
        return manga.generate(directory, text, Model(scene()))

    client = AutoComfy()
    manga_batch.start("demo", directory, storyboard, client, str(tmp_path / "comfy.log"))
    with pytest.raises(ValueError, match="already running"):
        manga_batch.start("demo", directory, storyboard, client, str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "done", state
    assert storyboarded == [2] and client.started == 1
    assert (state["pages_done"], state["pages_rendered"], state["chapters"]) == (2, 2, 2)
    assert len(client.queued) == 2 and all(any(n["class_type"] == "SaveImage" for n in w.values()) for w in client.queued)
    for n in (1, 2):
        record = manga_comfy.read_lettered(directory, texts[n])["1"]
        assert (tmp_path / "manga" / "renders" / record["file"]).is_file()

    again = AutoComfy()
    manga_batch.start("demo", directory, storyboard, again, str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "done" and state["pages_done"] == 2 and state["pages_rendered"] == 0
    assert again.queued == [] and storyboarded == [2]

    manga.edit(directory, texts[2], "update", 1, 1, {"lighting": "storm light"})
    third = AutoComfy()
    manga_batch.start("demo", directory, storyboard, third, str(tmp_path / "comfy.log"))
    assert wait_for(directory)["pages_rendered"] == 1 and len(third.queued) == 1


def test_batch_stop_finishes_current_page_and_start_resumes(tmp_path):
    texts = chapters(tmp_path)
    directory = str(tmp_path)
    for text in texts.values():
        manga.generate(directory, text, Model(scene()))
    client = AutoComfy()
    client.gate.clear()
    manga_batch.start("demo", directory, lambda n, t: None, client, str(tmp_path / "comfy.log"))
    for _ in range(200):
        if client.queued:
            break
        time.sleep(0.01)
    assert manga_batch.stop(directory)["status"] == "stopping"
    client.gate.set()
    state = wait_for(directory)
    assert state["status"] == "stopped" and state["pages_done"] == 1 and len(client.queued) == 1
    assert manga_batch.status(directory)["message"].startswith("Stopped")

    resumed = AutoComfy()
    manga_batch.start("demo", directory, lambda n, t: None, resumed, str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "done" and state["pages_rendered"] == 1 and len(resumed.queued) == 1


def test_batch_retries_out_of_memory_and_stops_on_other_errors(tmp_path):
    texts = chapters(tmp_path)
    directory = str(tmp_path)
    for text in texts.values():
        manga.generate(directory, text, Model(scene()))
    client = AutoComfy(errors=["Allocation on device 0 would exceed allowed memory. (out of memory)"])
    manga_batch.start("demo", directory, lambda n, t: None, client, str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "done" and len(client.queued) == 3

    (tmp_path / "manga" / "renders").rename(tmp_path / "old_renders")
    broken = AutoComfy(errors=["Value not in list: ckpt_name"])
    manga_batch.start("demo", directory, lambda n, t: None, broken, str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "failed" and "Chapter 1 page 1 failed in ComfyUI: Value not in list" in state["error"]
    assert len(broken.queued) == 1


def test_batch_skips_chapters_whose_storyboard_fails_and_reports_interrupted_runs(tmp_path):
    texts = chapters(tmp_path)
    directory = str(tmp_path)
    manga.generate(directory, texts[2], Model(scene()))

    def storyboard(number, text):
        raise RuntimeError("quota exhausted")
    manga_batch.start("demo", directory, storyboard, AutoComfy(), str(tmp_path / "comfy.log"))
    state = wait_for(directory)
    assert state["status"] == "done" and state["pages_done"] == 1
    assert state["skipped"] == ["Chapter 1: storyboard failed (quota exhausted)"]
    manga._write_json(manga_batch._path(directory), dict(state, status="running"))
    assert manga_batch.status(directory)["status"] == "stopped"


def test_start_local_launches_configured_comfyui_and_waits(tmp_path, monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(comfy_client, "reachable", lambda: next(answers))
    monkeypatch.setattr(comfy_client.time, "sleep", lambda s: None)
    launched = {}

    class Process:
        returncode = None

        def poll(self):
            return None

    def popen(args, **kwargs):
        launched.update(args=args, session=kwargs["start_new_session"])
        return Process()
    monkeypatch.setattr(comfy_client.subprocess, "Popen", popen)
    launcher = tmp_path / "comfyui"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(comfy_client.config, "COMFYUI_LAUNCHER", str(launcher))
    monkeypatch.setattr(comfy_client.config, "COMFYUI_URL", "http://127.0.0.1:8190")
    assert comfy_client.start_local(str(tmp_path / "logs" / "comfyui.log")) is True
    assert launched == {"args": [str(launcher), "--port", "8190"], "session": True}
    monkeypatch.setattr(comfy_client, "reachable", lambda: True)
    assert comfy_client.start_local(str(tmp_path / "comfyui.log")) is False
    monkeypatch.setattr(comfy_client, "reachable", lambda: False)
    monkeypatch.setattr(comfy_client.config, "COMFYUI_LAUNCHER", str(tmp_path / "missing"))
    with pytest.raises(comfy_client.ComfyError, match="COMFYUI_LAUNCHER"):
        comfy_client.start_local(str(tmp_path / "comfyui.log"))
    monkeypatch.setattr(comfy_client.config, "COMFYUI_URL", "http://10.0.0.5:8188")
    with pytest.raises(comfy_client.ComfyError, match="not on this machine"):
        comfy_client.start_local(str(tmp_path / "comfyui.log"))


def test_batch_route_start_status_stop(tmp_path, monkeypatch):
    import config
    from app import create_app
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    directory = tmp_path / "demo"
    directory.mkdir()
    texts = chapters(directory)
    for text in texts.values():
        manga.generate(str(directory), text, Model(scene()))
    fake = AutoComfy()
    for name in ("start_local", "options", "upload_image", "queue_prompt", "queue_ids", "history", "fetch"):
        monkeypatch.setattr(comfy_client, name, getattr(fake, name))
    client = create_app().test_client()
    assert client.get("/api/project/demo/manga/batch").json["batch"]["status"] == "idle"
    assert client.post("/api/project/demo/manga/batch", json={"action": "jump"}).status_code == 400
    assert client.post("/api/project/missing/manga/batch", json={"action": "start"}).status_code == 404
    started = client.post("/api/project/demo/manga/batch", json={"action": "start"})
    assert started.status_code == 202 and started.json["batch"]["status"] == "running"
    state = wait_for(str(directory))
    assert state["status"] == "done" and client.get("/api/project/demo/manga/batch").json["batch"]["pages_done"] == 2
    assert client.post("/api/project/demo/manga/batch", json={"action": "stop"}).json["batch"]["status"] == "done"
