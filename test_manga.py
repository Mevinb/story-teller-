import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from pipeline import manga
from pipeline import manga_render as render

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class Model:
    def __init__(self, *responses, error=None):
        self.responses = list(responses)
        self.error = error
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        assert "non-explicit" in kwargs["system"] or "consenting adults" in kwargs["system"]
        if self.error:
            raise self.error
        data = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return SimpleNamespace(as_json=lambda: data)


def scene(name="Maya", hook="A knock at the door"):
    return {
        "wardrobe": {name.lower(): "grey raincoat, blonde ponytail"},
        "pages": [{
            "page_turn_hook": hook,
            "panels": [
                {"size": "large", "shot": "establishing", "angle": "high", "setting": "rainy station",
                 "lighting": "cold dusk", "description": "The empty platform under rain.", "characters": [],
                 "dialogue": [{"speaker": "", "type": "narration", "text": "The last train was late."}]},
                {"size": "medium", "shot": "close-up", "angle": "eye level", "setting": "platform",
                 "description": "A skinny figure checks the clock.",
                 "characters": [{"name": name, "expression": "anxious, wide eyes", "pose": "standing",
                                 "action": "checking her watch, long black hair dripping"},
                                {"name": "Bartender", "expression": "bored"}],
                 "dialogue": [{"speaker": name, "type": "speech", "text": "Where is he?"},
                              {"speaker": "", "type": "sfx", "text": "DRIP"}]},
                {"size": "medium", "shot": "wide", "angle": "low", "description": "Headlights cut the rain.",
                 "characters": [], "dialogue": []},
            ]}]}


def project(tmp_path, chapter="# Chapter 1: Rain\n\nFirst scene prose.\n\n* * *\n\nSecond scene prose."):
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "chapter_001.md").write_text(chapter)
    (tmp_path / "state.json").write_text(json.dumps({"characters": {"Maya": {}, "Arun": {}}}))
    return chapter


def test_split_scenes_uses_separator_and_caps_long_scenes():
    title, chunks = manga.split_scenes("# Chapter 1: Rain\n\nA.\n\n* * *\n\nB.\n\nC.")
    assert title == "Chapter 1: Rain" and chunks == ["A.", "B.\n\nC."]
    long = "\n\n".join(["word " * 400] * 10)
    _, chunks = manga.split_scenes(long)
    assert len(chunks) > 1 and all(len(c) <= manga.MAX_SCENE_CHARS for c in chunks)


def test_clean_scene_locks_identity_and_routes_unknown_names():
    result = manga.clean_scene(scene(), ["Maya", "Arun"])
    panel = result["pages"][0]["panels"][1]
    assert result["wardrobe"] == {"Maya": "grey raincoat, ponytail"}
    assert panel["shot"] == "closeup" and panel["angle"] == "eye_level"
    assert panel["description"] == "A figure checks the clock."
    assert [c["name"] for c in panel["characters"]] == ["Maya"]
    assert panel["characters"][0]["action"] == "checking her watch, long hair dripping"
    assert panel["characters"][0]["expression"] == "anxious, wide eyes"
    assert panel["extras"] == "Bartender"
    assert result["warnings"]
    assert panel["dialogue"][0] == {"speaker": "Maya", "type": "speech", "text": "Where is he?"}
    with pytest.raises(ValueError):
        manga.clean_scene({"pages": []}, ["Maya"])
    with pytest.raises(ValueError):
        manga.clean_scene({"pages": [{"panels": [{"description": "x"}] * 9}]}, ["Maya"])
    with pytest.raises(ValueError):
        manga.clean_scene({"pages": [{"panels": [{"description": "skinny"}]}]}, ["Maya"])


def test_adult_genre_reaches_the_storyboard(tmp_path):
    chapter = project(tmp_path)
    (tmp_path / "state.json").write_text(json.dumps({"metadata": {"genre": "erotica"}, "characters": {"Maya": {}}}))
    model = Model(scene())
    manga.generate(str(tmp_path), chapter, model)
    assert "consenting adults" in model.calls[0]["system"]


def test_generate_caches_per_scene_and_keeps_prior_on_failure(tmp_path):
    chapter = project(tmp_path)
    model = Model(scene())
    value = manga.generate(str(tmp_path), chapter, model)
    assert value["status"] == "ready" and len(value["scenes"]) == 2
    assert len(model.calls) == 2
    assert "Maya" in model.calls[0]["prompt"] and "First scene prose." in model.calls[0]["prompt"]
    assert "WARDROBE FROM PREVIOUS SCENE" in model.calls[1]["prompt"]
    assert manga.generate(str(tmp_path), chapter, model) == value and len(model.calls) == 2
    failed = manga.generate(str(tmp_path), chapter, Model(error=RuntimeError("Quota exhausted")), force=True)
    assert failed["status"] == "failed" and failed["error"] == "Quota exhausted"
    assert failed["scenes"] == value["scenes"]
    assert manga.read(str(tmp_path), chapter + " edited")["status"] == "missing"


def test_regenerate_single_scene(tmp_path):
    chapter = project(tmp_path)
    manga.generate(str(tmp_path), chapter, Model(scene()))
    model = Model(scene(hook="New hook"))
    value = manga.generate(str(tmp_path), chapter, model, scene=1)
    assert len(model.calls) == 1 and "Second scene prose." in model.calls[0]["prompt"]
    assert value["scenes"][0]["pages"][0]["page_turn_hook"] == "A knock at the door"
    assert value["scenes"][1]["pages"][0]["page_turn_hook"] == "New hook"
    with pytest.raises(ValueError):
        manga.generate(str(tmp_path), chapter, model, scene=5)


def test_edit_panels_update_insert_delete_move_and_reroll(tmp_path, monkeypatch):
    chapter = project(tmp_path)
    directory = str(tmp_path)
    with pytest.raises(ValueError, match="ready"):
        manga.edit(directory, chapter, "update", 1, 1, {})
    manga.generate(directory, chapter, Model(scene()))
    panels = lambda value: value["scenes"][0]["pages"][0]["panels"]

    value = manga.edit(directory, chapter, "update", 1, 2, {
        "description": "Maya, now a redhead, waves.", "shot": "wide", "seed": 5, "extras": "",
        "characters": [{"name": "maya", "expression": "relieved"}, {"name": "Stranger"}],
        "dialogue": [{"speaker": "Maya", "type": "speech", "text": "There you are!", "pos": [1.4, "0.25"]},
                     {"type": "sfx", "text": "WAVE", "pos": [0.5]}]})
    panel = panels(value)[1]
    assert panel["description"] == "Maya, now a, waves." and panel["shot"] == "wide" and "seed" not in panel
    assert panel["characters"] == [{"name": "Maya", "expression": "relieved", "pose": "", "action": "", "outfit": ""}]
    assert panel["extras"] == "Stranger" and any("Stranger" in w for w in value["scenes"][0]["warnings"])
    assert panel["dialogue"] == [{"speaker": "Maya", "type": "speech", "text": "There you are!", "pos": [1.0, 0.25]},
                                 {"speaker": "", "type": "sfx", "text": "WAVE"}]
    assert manga.read(directory, chapter)["scenes"][0]["pages"][0]["panels"][1] == panel
    with pytest.raises(ValueError, match="description"):
        manga.edit(directory, chapter, "update", 1, 2, {"description": "  "})

    monkeypatch.setattr(manga.random, "randrange", lambda n: 1234)
    assert panels(manga.edit(directory, chapter, "reroll", 1, 2))[1]["seed"] == 1234
    inserted = panels(manga.edit(directory, chapter, "insert", 1, 2, {"description": "Close on the clock."}))
    assert len(inserted) == 4 and inserted[2]["description"] == "Close on the clock."
    assert inserted[2]["setting"] == inserted[1]["setting"] and inserted[2]["dialogue"] == [] and "seed" not in inserted[2]
    moved = panels(manga.edit(directory, chapter, "move", 1, 3, {"direction": "up"}))
    assert moved[1]["description"] == "Close on the clock." and moved[2]["seed"] == 1234
    with pytest.raises(ValueError):
        manga.edit(directory, chapter, "move", 1, 1, {"direction": "up"})
    assert len(panels(manga.edit(directory, chapter, "delete", 1, 2))) == 3
    for _ in range(5):
        manga.edit(directory, chapter, "insert", 1, 1)
    with pytest.raises(ValueError, match="at most"):
        manga.edit(directory, chapter, "insert", 1, 1)
    with pytest.raises(LookupError):
        manga.edit(directory, chapter, "update", 3, 1, {})
    with pytest.raises(LookupError):
        manga.edit(directory, chapter, "update", 1, 9, {})
    with pytest.raises(ValueError, match="op must be"):
        manga.edit(directory, chapter, "explode", 1, 1)
    single = manga.edit(directory, chapter, "delete", 2, 3)["scenes"][1]["pages"][0]["panels"]
    for _ in range(len(single) - 1):
        manga.edit(directory, chapter, "delete", 2, 1)
    with pytest.raises(ValueError, match="at least one"):
        manga.edit(directory, chapter, "delete", 2, 1)


def test_lettering_and_engine_style_settings():
    style = manga.clean_style({"letter_font": "/fonts/Comic.TTF", "letter_size": 9, "comfy": {
        "engine": "qwen", "qwen_unet": "q.gguf", "qwen_cfg": "2.5", "qwen_steps": 0, "qwen_resolution": 99999}})
    assert style["letter_font"] == "/fonts/Comic.TTF" and style["letter_size"] == 2.0
    assert style["comfy"]["engine"] == "qwen" and style["comfy"]["qwen_unet"] == "q.gguf"
    assert (style["comfy"]["qwen_cfg"], style["comfy"]["qwen_steps"], style["comfy"]["qwen_resolution"]) == (2.5, 1, 2048)
    style = manga.clean_style({"letter_font": "/etc/passwd", "comfy": {"engine": "dalle"}})
    assert style["letter_font"] == "" and style["comfy"]["engine"] == "noobai"


def test_interrupted_generation_and_prune(tmp_path):
    chapter = project(tmp_path)
    manga._save(str(tmp_path), chapter, {"status": "generating", "scenes": []})
    assert manga.read(str(tmp_path), chapter)["status"] == "failed"
    manga._save(str(tmp_path), "gone", {"status": "ready", "scenes": []})
    manga.prune(str(tmp_path))
    assert manga.read(str(tmp_path), "gone")["status"] == "missing"
    assert manga.read(str(tmp_path), chapter)["status"] == "failed"


def test_cast_and_style_storage(tmp_path):
    project(tmp_path)
    cast = manga.read_cast(str(tmp_path))
    assert list(cast) == ["Maya", "Arun"] and cast["Maya"]["reference"] == ""
    entry = manga.update_cast_entry(str(tmp_path), "Maya", {"identity": {"hair": "short black bob"}, "identity_tags": "Black Hair, bob cut", "reference": "../../etc"})
    assert entry["identity"]["hair"] == "short black bob" and entry["identity_tags"] == ["black hair", "bob cut"]
    assert entry["reference"] == ""
    manga.update_cast_entry(str(tmp_path), "Lena", {"notes": "extra"})
    assert list(manga.read_cast(str(tmp_path))) == ["Maya", "Arun", "Lena"]
    assert manga.delete_cast_entry(str(tmp_path), "Lena")
    with pytest.raises(ValueError):
        manga.update_cast_entry(str(tmp_path), "../x", {})
    style = manga.save_style(str(tmp_path), {"color": "color", "reading": "sideways", "panels_per_page": 40})
    assert style["color"] == "color" and style["reading"] == "rtl" and style["panels_per_page"] == 8
    assert style["genre"] == "" and manga.read_style(str(tmp_path)) == style
    (tmp_path / "state.json").write_text(json.dumps({"metadata": {"genre": "erotica"}}))
    assert manga.read_style(str(tmp_path))["genre"] == "erotica"
    assert "genre" not in json.loads((tmp_path / "manga" / "style.json").read_text())
    assert manga.save_style(str(tmp_path), {"genre": "romance"})["genre"] == "erotica"


def test_reference_upload_maps_identity_without_clothing(tmp_path, monkeypatch):
    project(tmp_path)
    analysis = {
        "person_detected": True, "backend_used": "fake",
        "demographics": {"apparent_age_range": "20-25", "apparent_gender": "Female"},
        "facial_features": {"hair": "long black hair", "eyes": "brown", "face_shape": "oval", "distinctive_marks": "None noted"},
        "body_structure": {"build": "slim", "body_shape": "Unspecified", "height_estimate": "Medium"},
        "clothing_style": {"outfit": "red dress"},
        "consistency_tags": ["black hair", "red dress", "brown eyes"],
    }
    monkeypatch.setattr(manga, "analyze_reference", lambda data, mime, mode=None: analysis)
    entry, warning = manga.set_reference(str(tmp_path), "Maya", PNG)
    assert warning == "" and entry["reference"].startswith("refs/maya-") and entry["reference"].endswith(".png")
    assert entry["identity"]["hair"] == "long black hair" and entry["identity"]["distinctive_marks"] == ""
    assert entry["identity"]["build"] == "slim"
    assert entry["identity_tags"] == ["black hair", "brown eyes"]
    assert (tmp_path / "manga" / entry["reference"]).read_bytes() == PNG
    jpeg = b"\xff\xd8\xff" + b"1" * 20
    entry, _ = manga.set_reference(str(tmp_path), "Maya", jpeg)
    assert entry["reference"].endswith(".jpg") and not list((tmp_path / "manga" / "refs").glob("*.png"))

    def broken(*args, **kwargs):
        raise RuntimeError("no backend")
    monkeypatch.setattr(manga, "analyze_reference", broken)
    entry, warning = manga.set_reference(str(tmp_path), "Arun", PNG)
    assert "manually" in warning and entry["reference"]
    with pytest.raises(ValueError):
        manga.set_reference(str(tmp_path), "Maya", b"GIF89a....")
    assert manga.delete_cast_entry(str(tmp_path), "Arun")
    assert manga.reference_path(str(tmp_path), "Arun") is None


def test_layout_reading_direction():
    panels = [{"size": "large"}, {"size": "medium"}, {"size": "medium"}, {"size": "small"}]
    rtl = render.layout(panels, "rtl")
    assert rtl["tiers"] == 3
    first, second = rtl["boxes"][1], rtl["boxes"][2]
    assert first["x"] > second["x"] and first["position"] == "middle tier, right"
    assert rtl["boxes"][0]["position"] == "top tier, full width"
    ltr = render.layout(panels, "ltr")
    assert ltr["boxes"][1]["x"] < ltr["boxes"][2]["x"]
    assert abs(sum({b["tier"]: b["h"] for b in rtl["boxes"]}.values()) - 1) < 0.01
    assert render.layout([{"size": "medium"}])["boxes"][0]["position"] == "full page"
    beside = render.layout([{"size": "medium"}, {"size": "large"}, {"size": "medium"}, {"size": "splash"}])
    assert beside["tiers"] == 3 and [b["tier"] for b in beside["boxes"]] == [1, 1, 2, 3]
    assert beside["boxes"][0]["x"] > beside["boxes"][1]["x"] and beside["boxes"][1]["w"] > beside["boxes"][0]["w"]
    trailing = render.layout([{"size": "large"}, {"size": "small"}], "ltr")
    assert trailing["tiers"] == 1 and trailing["boxes"][1]["x"] > trailing["boxes"][0]["x"]


def test_adult_genre_depicts_the_scene_unless_a_minor_is_present():
    cast = {"Maya": manga._blank("Maya"), "Arun": manga._blank("Arun")}
    storyboard = {"scenes": [{"index": 0, **manga.clean_scene(scene(), list(cast))}]}
    adult = manga.clean_style({"genre": "Erotic Romance"})
    page = render.render(storyboard, cast, adult)["pages"][0]
    assert "including nudity or sexual content" in page["natural"]
    assert "nsfw" not in page["panels"][1]["tags"]["negative"]
    minor = dict(cast["Maya"], identity=dict(cast["Maya"]["identity"], age_range="16"))
    page = render.render(storyboard, dict(cast, Maya=minor), adult)["pages"][0]
    assert "strictly nonsexually" in page["natural"] and "nsfw" in page["panels"][1]["tags"]["negative"]
    young = scene()
    young["pages"][0]["panels"][1]["description"] = "A teenager checks the clock."
    board = {"scenes": [{"index": 0, **manga.clean_scene(young, list(cast))}]}
    page = render.render(board, cast, adult)["pages"][0]
    assert "strictly nonsexually" in page["natural"]
    explicit = scene()
    explicit["pages"][0]["panels"][1]["description"] = "They have sex on the platform."
    board = {"scenes": [{"index": 0, **manga.clean_scene(explicit, list(cast))}]}
    page = render.render(board, cast, manga.clean_style({}))["pages"][0]
    assert "including nudity or sexual content" in page["natural"]


def test_render_formats_use_cast_identity_and_scene_wardrobe(tmp_path):
    cast = {"Maya": dict(manga._blank("Maya"), reference="refs/maya-1.png",
                         identity=dict(manga._blank("Maya")["identity"], gender="female", hair="short black bob"),
                         identity_tags=["black hair", "bob cut"]),
            "Arun": manga._blank("Arun")}
    storyboard = {"scenes": [{"index": 0, **manga.clean_scene(scene(), list(cast))}]}
    style = manga.clean_style({})
    out = render.render(storyboard, cast, style)
    page = out["pages"][0]
    assert page["number"] == 1 and page["references"][0] == {"image": 1, "name": "Maya", "file": "refs/maya-1.png", "has_reference": True}
    assert "Image 1 = Maya" in page["natural"] and "Do not copy clothing" in page["natural"]
    assert "short black bob" in page["natural"] and "wearing grey raincoat, ponytail" in page["natural"]
    assert 'Speech bubble from Maya: "Where is he?"' in page["natural"]
    assert "right-to-left" in page["natural"] and "non-explicit" in page["natural"]
    tags = page["panels"][1]["tags"]
    assert "monochrome" in tags["positive"] and "1girl" in tags["positive"] and "close-up" in tags["positive"]
    assert "BREAK black hair, bob cut, grey raincoat" in tags["positive"]
    assert "nsfw" in tags["negative"] and tags["references"] == [{"name": "Maya", "file": "refs/maya-1.png"}]
    assert "no humans" in page["panels"][2]["tags"]["positive"]
    assert "Panel 2 [speech] Maya: Where is he?" in page["lettering"]
    assert any("Bartender" in w for w in out["warnings"])
    cast["Maya"]["reference"] = ""
    assert any("Maya has no reference" in w for w in render.render(storyboard, cast, style)["warnings"])
    text = render.export_text(out, "tags", "panel")
    assert "Page 1 · Panel 2" in text and "Negative prompt:" in text
    assert "Attach: Image 1: refs/maya-1.png" in render.export_text(out, "natural", "page")
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "maya-1.png").write_bytes(PNG)
    archive = zipfile.ZipFile(io.BytesIO(render.export_zip(out, storyboard, str(tmp_path))))
    assert {"prompts_natural_pages.txt", "prompts_tags_panels.txt", "layout.json", "lettering.txt",
            "storyboard.json", "refs/maya-1.png"} <= set(archive.namelist())


def test_api_cast_style_storyboard_and_export(tmp_path, monkeypatch):
    import time
    import config
    import app as server
    from app import create_app
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    directory = tmp_path / "demo"
    directory.mkdir()
    project(directory)
    model = Model(scene())

    class Pipeline:
        def __init__(self, name, **kwargs):
            self.cloud_model, self._cloud_available = model, True
    monkeypatch.setattr(server, "PipelineOrchestrator", Pipeline)
    monkeypatch.setattr(server, "_current_pipeline_kwargs", lambda: {})
    monkeypatch.setattr(manga, "analyze_reference", lambda data, mime, mode=None: {
        "demographics": {"apparent_gender": "female"}, "facial_features": {"hair": "short black bob"}, "consistency_tags": ["black hair"]})
    client = create_app().test_client()

    overview = client.get("/api/project/demo/manga").json
    assert [c["name"] for c in overview["cast"]] == ["Maya", "Arun"] and overview["style"]["reading"] == "rtl"
    assert client.get("/api/project/missing/manga").status_code == 404
    assert client.put("/api/project/demo/manga/style", json={"color": "color"}).json["style"]["color"] == "color"
    assert client.put("/api/project/demo/manga/cast/Arun", json={"notes": "scar on chin"}).json["entry"]["notes"] == "scar on chin"
    upload = client.post("/api/project/demo/manga/cast/Maya/reference", data={"image": (io.BytesIO(PNG), "maya.png")},
                         content_type="multipart/form-data")
    assert upload.status_code == 200 and upload.json["entry"]["identity"]["hair"] == "short black bob"
    assert client.get("/api/project/demo/manga/cast/Maya/reference").data == PNG
    assert client.get("/api/project/demo/manga/cast/Arun/reference").status_code == 404
    bad = client.post("/api/project/demo/manga/cast/Maya/reference", data={"image": (io.BytesIO(b"nope"), "x.txt")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400

    assert client.get("/api/project/demo/manga/chapter/1").json["status"] == "missing"
    assert client.get("/api/project/demo/manga/chapter/2").status_code == 404
    assert client.get("/api/project/demo/manga/chapter/1/export").status_code == 404
    assert client.post("/api/project/demo/manga/chapter/1", json={"scene": 0}).status_code == 400
    assert client.post("/api/project/demo/manga/chapter/1", json={}).status_code == 202
    for _ in range(100):
        result = client.get("/api/project/demo/manga/chapter/1").json
        if result["status"] != "generating":
            break
        time.sleep(0.05)
    assert result["status"] == "ready" and result["scene_count"] == 2 and len(result["pages"]) == 2
    assert "Image 1 = Maya" in result["pages"][0]["natural"] and "full-color" in result["pages"][0]["natural"]
    assert result["pages"][1]["number"] == 2 and result["scenes"][1] == {"index": 1, "excerpt": "Second scene prose.", "pages": 1}
    text = client.get("/api/project/demo/manga/chapter/1/export?format=tags&unit=panel")
    assert text.status_code == 200 and "Negative prompt:" in text.get_data(as_text=True)
    archive = zipfile.ZipFile(io.BytesIO(client.get("/api/project/demo/manga/chapter/1/export?format=zip").data))
    assert any(n.startswith("refs/maya-") for n in archive.namelist())
    assert client.get("/api/project/demo/manga/chapter/1/export?format=pdf").status_code == 400
    assert client.post("/api/project/demo/manga/chapter/1", json={"scene": 1}).status_code == 202
    for _ in range(100):
        if ("demo", "manga:1") not in server._prompt_jobs:
            break
        time.sleep(0.05)
    assert client.delete("/api/project/demo/manga/cast/Maya").json["status"] == "ok"
    assert not list((directory / "manga" / "refs").glob("maya-*"))


def test_scene_outline_saved_with_chapter_and_used_as_planner_notes(tmp_path):
    from pipeline.orchestrator import PipelineOrchestrator
    chapter = project(tmp_path)
    (tmp_path / "logs").mkdir()
    pipeline = PipelineOrchestrator.__new__(PipelineOrchestrator)
    pipeline.chapters_dir, pipeline.logs_dir = str(tmp_path / "chapters"), str(tmp_path / "logs")
    pipeline._log = lambda *args, **kwargs: None
    plans = [{"summary": "Maya waits", "location": "station", "characters_present": ["Maya"]},
             {"summary": "Arun arrives", "location": "platform", "characters_present": ["Arun"]}]
    pipeline._save_scene_outline(1, plans, chapter)
    assert (tmp_path / "chapters" / "chapter_001.md").read_text() == chapter
    outline = manga.scene_outline(str(tmp_path), 1, chapter)
    assert outline[1] == {"summary": "Arun arrives", "location": "platform", "characters": ["Arun"]}
    assert manga.scene_outline(str(tmp_path), 1, chapter + " edited") == []
    model = Model(scene())
    manga.generate(str(tmp_path), chapter, model, outline=outline)
    assert "PLANNER NOTES (context only; the prose wins): summary: Arun arrives; location: platform; characters: Arun" in model.calls[1]["prompt"]
    model = Model(scene())
    manga.generate(str(tmp_path), chapter, model, force=True, outline=outline[:1])
    assert "PLANNER NOTES" not in model.calls[0]["prompt"]
    pipeline._clear_pending_chapter_artifacts(1)
    assert not (tmp_path / "logs" / "chapter_001_scenes.json").exists()
