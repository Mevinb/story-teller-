import io
import json
import urllib.error
import zipfile

import pytest
from PIL import Image

from pipeline import comfy_client, manga, manga_comfy, manga_letter
from test_manga import PNG, project, scene

OUTPUTS = {"CheckpointLoaderSimple": 3, "LoraLoader": 2, "CLIPTextEncode": 1, "EmptyLatentImage": 1, "KSampler": 1,
           "VAEDecode": 1, "ImageScale": 1, "EmptyImage": 1, "ImageCompositeMasked": 1, "SaveImage": 0,
           "UnetLoaderGGUF": 1, "UNETLoader": 1, "CLIPLoader": 1, "VAELoader": 1, "LoadImage": 2,
           "TextEncodeQwenImage21": 3}


def image_bytes(size=(64, 96), color=(200, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def cast_with_loras():
    cast = {"Maya": manga._clean_entry("Maya", {"identity": {"gender": "female"}, "identity_tags": ["black hair"],
                                                "lora": {"name": "chars/maya.safetensors", "strength": 0.9, "trigger": "MayaChar"}}),
            "Arun": manga._clean_entry("Arun", {"identity": {"gender": "male"}, "lora": {"name": "arun.safetensors"}})}
    return cast


def storyboard(cast):
    data = scene()
    data["pages"][0]["panels"][2]["characters"] = [{"name": "Maya", "expression": "smiling"}, {"name": "Arun", "expression": "calm"}]
    return {"scenes": [{"index": 0, **manga.clean_scene(data, list(cast))}]}


def check_graph(graph):
    for node_id, node in graph.items():
        assert node["class_type"] in OUTPUTS, node["class_type"]
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in graph and value[1] < OUTPUTS[graph[value[0]]["class_type"]]
    assert sum(n["class_type"] == "SaveImage" for n in graph.values()) == 1


def by_title(graph, title):
    return next(n for n in graph.values() if n["_meta"]["title"] == title)


def test_page_workflow_is_valid_core_graph_with_panel_loras():
    cast = cast_with_loras()
    style = manga.clean_style({})
    page = manga_comfy.find_page(storyboard(cast), 1)
    graph = manga_comfy.page_workflow(page, cast, style, "storyteller/demo/ch001_p01")
    check_graph(graph)
    assert by_title(graph, "NoobAI checkpoint")["inputs"]["ckpt_name"] == "NoobAI-XL-v1.1.safetensors"
    loras = {n["_meta"]["title"]: n["inputs"] for n in graph.values() if n["class_type"] == "LoraLoader"}
    assert loras["Panel 2 LoRA chars/maya.safetensors"]["strength_model"] == 0.9
    assert loras["Panel 3 LoRA chars/maya.safetensors"]["strength_model"] == 0.6
    assert loras["Panel 3 LoRA arun.safetensors"]["strength_clip"] == 0.6
    assert not any(t.startswith("Panel 1 LoRA") for t in loras)
    sampler = by_title(graph, "Panel 2 sampler")["inputs"]
    assert (sampler["steps"], sampler["cfg"], sampler["sampler_name"], sampler["scheduler"]) == (28, 5.0, "euler_ancestral", "normal")
    lora_node = next(k for k, n in graph.items() if n["_meta"]["title"] == "Panel 2 LoRA chars/maya.safetensors")
    assert sampler["model"] == [lora_node, 0]
    positive = by_title(graph, "Panel 2 positive")["inputs"]["text"]
    assert positive.startswith("masterpiece, best quality, newest, absurdres, highres, safe")
    assert "mayachar" in positive and "black hair" in positive and "BREAK" not in positive and "speech bubble" not in positive
    negative = by_title(graph, "Panel 2 negative")["inputs"]["text"]
    assert all(t in negative for t in ("worst quality", "nsfw", "speech bubble", "furry"))
    for node in graph.values():
        if node["class_type"] == "EmptyLatentImage":
            assert node["inputs"]["width"] % 64 == 0 and node["inputs"]["height"] % 64 == 0
    page_node = by_title(graph, "Page")["inputs"]
    assert (page_node["width"], page_node["height"], page_node["color"]) == (1600, 2400, 0xFFFFFF)
    first, second = by_title(graph, "Panel 2 placement")["inputs"], by_title(graph, "Panel 3 placement")["inputs"]
    assert first["x"] > second["x"]
    fit = by_title(graph, "Panel 2 fit")["inputs"]
    assert first["x"] + fit["width"] <= 1600 - 24 and fit["crop"] == "center"
    assert by_title(graph, "Panel 1 placement")["inputs"]["y"] == 24 + 8
    assert by_title(graph, "Save page")["inputs"]["filename_prefix"] == "storyteller/demo/ch001_p01"


def test_adult_genre_removes_the_safety_rating_from_workflows():
    cast = cast_with_loras()
    style = manga.clean_style({"genre": "erotica"})
    page = manga_comfy.find_page(storyboard(cast), 1)
    graph = manga_comfy.page_workflow(page, cast, style, "p")
    positive = by_title(graph, "Panel 2 positive")["inputs"]["text"]
    assert positive.startswith("masterpiece, best quality") and "safe" not in positive.split(", ")
    assert "nsfw" not in by_title(graph, "Panel 2 negative")["inputs"]["text"]
    style = manga.clean_style({"genre": "erotica", "comfy": {"engine": "qwen"}})
    graph = manga_comfy.page_workflow(page, cast, style, "p", {})
    encode = by_title(graph, "Panel 2 prompt")["inputs"]
    assert "including nudity or sexual content" in encode["prompt"] and "nsfw" not in encode["negative_prompt"]
    cast["Maya"]["identity"]["age_range"] = "15"
    graph = manga_comfy.page_workflow(page, cast, style, "p", {})
    assert "strictly nonsexually" in by_title(graph, "Panel 2 prompt")["inputs"]["prompt"]


def test_panel_workflow_seed_and_style_settings():
    cast = cast_with_loras()
    style = manga.clean_style({"reading": "ltr", "comfy": {"steps": 9, "cfg": "4.5", "border": 0, "seed_offset": 5,
                                                           "checkpoint": "other.safetensors", "page_width": 10}})
    assert style["comfy"]["page_width"] == 512 and style["comfy"]["cfg"] == 4.5
    page = manga_comfy.find_page(storyboard(cast), 1)
    graph = manga_comfy.panel_workflow(page, 2, cast, style, "p")
    check_graph(graph)
    assert by_title(graph, "NoobAI checkpoint")["inputs"]["ckpt_name"] == "other.safetensors"
    assert manga_comfy.missing_requirements(graph, {"checkpoints": ["other.safetensors"]}) == ["chars/maya.safetensors"]
    assert manga_comfy.missing_requirements(graph, {"checkpoints": ["other.safetensors"],
                                                    "loras": ["chars/maya.safetensors"]}) == []
    seed = by_title(graph, "Panel 2 sampler")["inputs"]["seed"]
    assert seed == manga_comfy.panel_seed(page["panels"][1], style)
    assert seed == (manga_comfy.panel_seed(page["panels"][1], manga.clean_style({})) + 5) % 2 ** 32
    relettered = dict(page["panels"][1], dialogue=[])
    assert manga_comfy.panel_seed(relettered, style) == seed
    assert manga_comfy.panel_seed(dict(relettered, seed=7), style) == 12
    border_free = manga_comfy.page_workflow(page, cast, style, "p")
    assert not any(n["_meta"]["title"].endswith("border") for n in border_free.values())
    assert manga_comfy.panel_size(3000, 100) == (1792, 576) and manga_comfy.panel_size(500, 500) == (1024, 1024)
    files = manga_comfy.workflow_files(storyboard(cast), cast, style, "demo", 1)
    assert set(files) == {"comfyui/page_01.json", "comfyui/page_01_panel_1.json", "comfyui/page_01_panel_2.json",
                          "comfyui/page_01_panel_3.json"}


def test_qwen_workflows_use_reference_images_instead_of_loras():
    cast = cast_with_loras()
    cast["Maya"]["reference"] = "refs/maya-1.png"
    style = manga.clean_style({"comfy": {"engine": "qwen"}})
    refs = manga_comfy.reference_names("demo", cast)
    assert refs == {"Maya": "storyteller-demo-maya-1.png"}
    page = manga_comfy.find_page(storyboard(cast), 1)
    graph = manga_comfy.page_workflow(page, cast, style, "p", refs)
    check_graph(graph)
    assert not any(n["class_type"] in ("LoraLoader", "CheckpointLoaderSimple") for n in graph.values())
    assert by_title(graph, "Qwen Image 2.1 model") == {"class_type": "UnetLoaderGGUF", "_meta": {"title": "Qwen Image 2.1 model"},
                                                       "inputs": {"unet_name": "qwen_image_2.1_Q4_K_M.gguf"}}
    assert by_title(graph, "Qwen Image 2.1 text encoder")["inputs"]["type"] == "qwen_image"
    loads = [k for k, n in graph.items() if n["class_type"] == "LoadImage"]
    assert len(loads) == 1 and graph[loads[0]]["inputs"]["image"] == "storyteller-demo-maya-1.png"
    encode = by_title(graph, "Panel 3 prompt")["inputs"]
    assert encode["images.image_1"] == [loads[0], 0] and "images.image_2" not in encode
    assert "<image1> is Maya" in encode["prompt"] and "Arun" in encode["prompt"] and "speech bubbles" in encode["prompt"]
    assert "Headlights" in encode["prompt"] and "clock" not in encode["prompt"] and "non-explicit" in encode["prompt"]
    assert "Draw Maya with exactly the face" in encode["prompt"]
    outfit = by_title(graph, "Panel 2 prompt")["inputs"]["prompt"]
    assert "Maya wears grey raincoat, ponytail instead of the clothes in <image1>." in outfit
    assert "images.image_1" not in by_title(graph, "Panel 1 prompt")["inputs"]
    sampler = by_title(graph, "Panel 3 sampler")["inputs"]
    assert (sampler["steps"], sampler["cfg"], sampler["sampler_name"], sampler["scheduler"]) == (25, 1.0, "euler", "simple")
    assert encode["resolution"] == 768
    assert sampler["positive"] == [next(k for k, n in graph.items() if n["_meta"]["title"] == "Panel 3 prompt"), 0]
    assert sampler["negative"][1] == 1
    installed = {"unets": ["qwen_image_2.1_Q4_K_M.gguf"], "clips": ["qwen3vl_8b_int8_convrot.safetensors"],
                 "vaes": ["qwen_image_2.1_vae_bf16.safetensors"], "nodes": ["TextEncodeQwenImage21"]}
    assert manga_comfy.missing_requirements(graph, installed) == ["the ComfyUI-GGUF custom nodes (needed for .gguf models)"]
    style = manga.clean_style({"comfy": {"engine": "qwen", "qwen_unet": "qwen_image_2.1_bf16.safetensors"}})
    panel = manga_comfy.panel_workflow(page, 2, cast, style, "p", refs)
    check_graph(panel)
    assert by_title(panel, "Qwen Image 2.1 model")["inputs"] == {"unet_name": "qwen_image_2.1_bf16.safetensors",
                                                                 "weight_dtype": "default"}
    assert manga_comfy.reference_uploads(panel, "demo", cast, "/nowhere") == []


def test_lettering_composes_panels_and_places_balloons(tmp_path):
    full, red = tmp_path / "page.png", tmp_path / "red.png"
    Image.new("RGB", (400, 600), (0, 0, 255)).save(full)
    red.write_bytes(image_bytes())
    rects = [(10, 10, 380, 280), (10, 310, 180, 280), (210, 310, 180, 280)]
    canvas = manga_letter.compose((400, 600), 4, rects, [(str(full), rects[0]), (str(red), None), (str(red), None)])
    assert canvas.getpixel((200, 100)) == (0, 0, 255) and canvas.getpixel((100, 450))[0] > 150
    assert canvas.getpixel((211, 311)) == (0, 0, 0) and canvas.getpixel((5, 5)) == (255, 255, 255)
    inner = [(x + 4, y + 4, w - 8, h - 8) for x, y, w, h in rects]
    panels = [{"dialogue": [{"type": "speech", "text": "First line here"}, {"type": "thought", "text": "Second"},
                            {"type": "sfx", "text": "BANG"}]},
              {"dialogue": [{"type": "narration", "text": "Meanwhile."}]},
              {"dialogue": [{"type": "speech", "text": "Moved", "pos": [0.5, 1.0]}]}]
    style = manga.clean_style({})
    bubbles, warnings = manga_letter.letter(canvas, panels, inner, style)
    assert warnings == [] and [(b["panel"], b["line"], b["type"]) for b in bubbles] == [
        (1, 0, "speech"), (1, 1, "thought"), (1, 2, "sfx"), (2, 0, "narration"), (3, 0, "speech")]
    for b in bubbles:
        x, y, w, h = inner[b["panel"] - 1]
        assert x / 400 - 0.001 <= b["x"] and b["x"] + b["w"] <= (x + w) / 400 + 0.001
        assert y / 600 - 0.001 <= b["y"] and b["y"] + b["h"] <= (y + h) / 600 + 0.001
    assert bubbles[0]["x"] > bubbles[1]["x"] and bubbles[2]["y"] > bubbles[0]["y"]
    assert bubbles[4]["y"] + bubbles[4]["h"] == pytest.approx((310 + 4 + 272) / 600, abs=0.002)
    centre = bubbles[0]
    assert canvas.getpixel((round((centre["x"] + centre["w"] / 2) * 400), round((centre["y"] + 0.004) * 600))) != (0, 0, 255)
    ltr, _ = manga_letter.letter(canvas.copy(), panels[:1], inner[:1], dict(style, reading="ltr"))
    assert ltr[0]["x"] < ltr[1]["x"]
    assert manga_letter.font_path(dict(style, letter_font="/missing.ttf"))[1].startswith("Lettering font")
    assert manga_letter.png(canvas).startswith(b"\x89PNG")


def test_lora_and_comfy_style_storage(tmp_path):
    project(tmp_path)
    entry = manga.update_cast_entry(str(tmp_path), "Maya", {"lora": {"name": "../../evil.safetensors", "strength": 9}})
    assert entry["lora"] == {"name": "", "strength": 2.0, "trigger": ""}
    entry = manga.update_cast_entry(str(tmp_path), "Maya", {"lora": {"name": "owo/maya.safetensors", "trigger": "Maya"}})
    assert entry["lora"]["name"] == "owo/maya.safetensors" and entry["lora"]["strength"] == 0.8
    manga.save_style(str(tmp_path), {"comfy": {"steps": 40}})
    style = manga.save_style(str(tmp_path), {"comfy": {"gutter": 10}})
    assert style["comfy"]["steps"] == 40 and style["comfy"]["gutter"] == 10


def test_client_parses_combo_formats_and_prompt_errors(monkeypatch):
    replies = {
        "/object_info/CheckpointLoaderSimple": {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["NoobAI-XL-v1.1.safetensors"], {}]}}}},
        "/object_info/LoraLoader": {"LoraLoader": {"input": {"required": {"lora_name": ["COMBO", {"options": ["a.safetensors"]}]}}}},
        "/object_info/UNETLoader": {"UNETLoader": {"input": {"required": {"unet_name": [["q.safetensors", "q.gguf"]]}}}},
        "/object_info/UnetLoaderGGUF": {"UnetLoaderGGUF": {"input": {"required": {"unet_name": [["q.gguf"]]}}}},
        "/object_info/CLIPLoader": {"CLIPLoader": {"input": {"required": {"clip_name": [["te.safetensors"]]}}}},
        "/object_info/VAELoader": {},
        "/object_info/KSampler": {"KSampler": {"input": {"required": {"sampler_name": [["euler_ancestral"]], "scheduler": [["normal"]]}}}},
        "/object_info/TextEncodeQwenImage21": {"TextEncodeQwenImage21": {"input": {}}},
    }
    monkeypatch.setattr(comfy_client, "_json", lambda path, body=None, timeout=10: replies[path])
    assert comfy_client.options() == {
        "checkpoints": ["NoobAI-XL-v1.1.safetensors"], "loras": ["a.safetensors"], "unets": ["q.safetensors", "q.gguf"],
        "clips": ["te.safetensors"], "vaes": [], "samplers": ["euler_ancestral"], "schedulers": ["normal"],
        "nodes": ["CLIPLoader", "CheckpointLoaderSimple", "KSampler", "LoraLoader", "TextEncodeQwenImage21",
                  "UNETLoader", "UnetLoaderGGUF"]}

    sent = {}

    class Reply:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"name": self.name, "subfolder": "", "type": "input"}).encode()

    def urlopen(request, timeout):
        sent.update(url=request.full_url, body=request.data, type=request.headers["Content-type"])
        return Reply(sent.get("reply", "storyteller-demo-maya.png"))
    monkeypatch.setattr(comfy_client.urllib.request, "urlopen", urlopen)
    assert comfy_client.upload_image("storyteller-demo-maya.png", PNG) == "storyteller-demo-maya.png"
    assert sent["url"].endswith("/upload/image") and sent["type"].startswith("multipart/form-data; boundary=")
    assert b'filename="storyteller-demo-maya.png"' in sent["body"] and PNG in sent["body"]
    assert b'name="overwrite"\r\n\r\ntrue' in sent["body"]
    sent["reply"] = "storyteller-demo-maya (1).png"
    with pytest.raises(comfy_client.ComfyError):
        comfy_client.upload_image("storyteller-demo-maya.png", PNG)

    def reject(path, body=None, timeout=10):
        detail = {"error": {"message": "Prompt outputs failed validation"},
                  "node_errors": {"5": {"class_type": "LoraLoader", "errors": [{"message": "Value not in list", "details": "lora_name: x"}]}}}
        raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(json.dumps(detail).encode()))
    monkeypatch.setattr(comfy_client, "_json", reject)
    with pytest.raises(comfy_client.ComfyError, match="LoraLoader: Value not in list lora_name: x"):
        comfy_client.queue_prompt({})
    monkeypatch.setattr(comfy_client.config, "COMFYUI_URL", "file:///etc")
    with pytest.raises(comfy_client.ComfyError):
        comfy_client.base_url()


class FakeComfy:
    def __init__(self):
        self.reachable = True
        self.queued = []
        self.running, self.pending, self.histories = set(), set(), {}
        self.images, self.uploads = {}, []

    def _check(self):
        if not self.reachable:
            raise urllib.error.URLError("refused")

    def options(self):
        self._check()
        return {"checkpoints": ["NoobAI-XL-v1.1.safetensors"], "loras": ["chars/maya.safetensors"],
                "samplers": ["euler_ancestral"], "schedulers": ["normal"]}

    def queue_prompt(self, workflow):
        self._check()
        self.queued.append(workflow)
        prompt_id = f"id-{len(self.queued)}"
        self.pending.add(prompt_id)
        return prompt_id

    def queue_ids(self):
        self._check()
        return self.running, self.pending

    def history(self, prompt_id):
        self._check()
        return self.histories.get(prompt_id)

    def fetch(self, image):
        return self.images.get(image["filename"], PNG)

    def upload_image(self, filename, data):
        self._check()
        self.uploads.append((filename, data))
        return filename


def test_render_routes_queue_poll_and_serve(tmp_path, monkeypatch):
    import config
    from app import create_app
    from test_manga import Model
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    directory = tmp_path / "demo"
    directory.mkdir()
    chapter = project(directory)
    fake = FakeComfy()
    for name in ("options", "queue_prompt", "queue_ids", "history", "fetch"):
        monkeypatch.setattr(comfy_client, name, getattr(fake, name))
    client = create_app().test_client()
    base = "/api/project/demo/manga/chapter/1"

    assert client.post(base + "/render", json={"page": 1}).status_code == 404
    manga.generate(str(directory), chapter, Model(scene()))
    status = client.get("/api/manga/comfy/status").json
    assert status["reachable"] and status["loras"] == ["chars/maya.safetensors"]
    workflow = client.get(base + "/workflow?page=1&panel=2")
    assert workflow.status_code == 200 and "attachment" in workflow.headers["Content-Disposition"]
    check_graph(workflow.json)
    assert client.get(base + "/workflow?page=9").status_code == 400

    manga.update_cast_entry(str(directory), "Maya", {"lora": {"name": "missing.safetensors"}})
    missing = client.post(base + "/render", json={"page": 1})
    assert missing.status_code == 400 and "missing.safetensors" in missing.json["error"]
    manga.update_cast_entry(str(directory), "Maya", {"lora": {"name": "chars/maya.safetensors"}})
    queued = client.post(base + "/render", json={"page": 1})
    assert queued.status_code == 202 and queued.json["job"]["status"] == "queued"
    assert fake.queued[0][next(iter(fake.queued[0]))]["class_type"] == "CheckpointLoaderSimple"
    assert client.post(base + "/render", json={"page": 1, "panel": 2}).status_code == 202
    assert client.post(base + "/render", json={"page": 1, "panel": 7}).status_code == 400

    fake.pending.discard("id-1")
    fake.running.add("id-1")
    jobs = {j["key"]: j for j in client.get(base + "/render").json["jobs"]}
    assert jobs["p01"]["status"] == "running" and jobs["p01_panel2"]["status"] == "queued"

    fake.histories["id-1"] = {"status": {"status_str": "success", "completed": True},
                              "outputs": {"20": {"images": [{"filename": "a.png", "subfolder": "storyteller/demo", "type": "output"}]}}}
    fake.histories["id-2"] = {"status": {"status_str": "error", "messages": [["execution_error", {"exception_message": "CUDA out of memory"}]]}}
    jobs = {j["key"]: j for j in client.get(base + "/render").json["jobs"]}
    assert jobs["p01"]["status"] == "done" and not jobs["p01"]["stale"]
    assert jobs["p01_panel2"]["status"] == "failed"
    assert jobs["p01_panel2"]["error"].startswith("ComfyUI ran out of GPU memory. Render again")
    assert jobs["p01_panel2"]["error"].endswith("CUDA out of memory")
    assert client.get(jobs["p01"]["url"]).data == PNG
    assert client.get(base + "/render/..%2Fcast.json").status_code == 404

    fake.queue_prompt({})
    fake.pending.clear()
    page = manga_comfy.find_page(manga.read(str(directory), chapter), 1)
    manga_comfy.record_job(str(directory), chapter, dict(page, panels=[{"other": 1}] + page["panels"][1:]), 1, "id-3",
                           manga.read_style(str(directory)))
    jobs = {j["key"]: j for j in client.get(base + "/render").json["jobs"]}
    assert jobs["p01_panel1"]["status"] == "failed" and "no longer" in jobs["p01_panel1"]["error"]
    assert jobs["p01_panel1"]["stale"]

    fake.reachable = False
    assert client.get("/api/manga/comfy/status").json["reachable"] is False
    assert client.post(base + "/render", json={"page": 1}).status_code == 503
    archive = zipfile.ZipFile(io.BytesIO(client.get(base + "/export?format=zip").data))
    assert "comfyui/page_01.json" in archive.namelist() and "comfyui/page_01_panel_3.json" in archive.namelist()

    (directory / "chapters" / "chapter_001.md").write_text("Edited prose")
    manga.prune(str(directory))
    assert not list((directory / "manga" / "renders").iterdir())


def test_edit_qwen_render_and_lettered_page_routes(tmp_path, monkeypatch):
    import config
    from app import create_app
    from test_manga import Model
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    directory = tmp_path / "demo"
    directory.mkdir()
    chapter = project(directory)
    fake = FakeComfy()
    fake.options = lambda: {"unets": ["qwen_image_2.1_Q4_K_M.gguf"], "clips": ["qwen3vl_8b_int8_convrot.safetensors"],
                            "vaes": ["qwen_image_2.1_vae_bf16.safetensors"],
                            "nodes": ["TextEncodeQwenImage21", "UnetLoaderGGUF"]}
    for name in ("options", "queue_prompt", "queue_ids", "history", "fetch", "upload_image"):
        monkeypatch.setattr(comfy_client, name, getattr(fake, name))
    monkeypatch.setattr(manga, "analyze_reference", lambda data, mime, mode=None: {})
    client = create_app().test_client()
    base = "/api/project/demo/manga/chapter/1"
    manga.generate(str(directory), chapter, Model(scene()))
    manga.save_style(str(directory), {"comfy": {"engine": "qwen", "page_width": 800, "page_height": 1200}})
    reference = image_bytes((32, 32), (0, 200, 0))
    manga.set_reference(str(directory), "Maya", reference)

    edited = client.post(base + "/edit", json={"op": "update", "page": 1, "panel": 2, "lighting": "harsh neon"})
    assert edited.status_code == 200 and edited.json["pages"][0]["panels"][1]["lighting"] == "harsh neon"
    assert "harsh neon" in edited.json["pages"][0]["panels"][1]["natural"]
    assert client.post(base + "/edit", json={"op": "update", "page": 4, "panel": 1}).status_code == 404
    assert client.post(base + "/edit", json={"op": "move", "page": 2, "panel": 1, "direction": "up"}).status_code == 400
    assert client.post("/api/project/demo/manga/chapter/3/edit", json={}).status_code == 404

    assert client.post(base + "/lettered", json={"page": 1}).json["error"].startswith("Render panels 1, 2, 3")
    queued = client.post(base + "/render", json={"page": 1})
    assert queued.status_code == 202
    assert fake.uploads == [(f"storyteller-demo-{manga.reference_path(str(directory), 'Maya').rsplit('/', 1)[1]}", reference)]
    graph = fake.queued[0]
    assert any(n["class_type"] == "LoadImage" for n in graph.values())
    assert not any(n["class_type"] == "CheckpointLoaderSimple" for n in graph.values())

    page_render = io.BytesIO()
    Image.new("RGB", (800, 1200), (0, 0, 255)).save(page_render, "PNG")
    fake.images["page.png"] = page_render.getvalue()
    fake.pending.clear()
    fake.histories["id-1"] = {"status": {"status_str": "success"},
                              "outputs": {"9": {"images": [{"filename": "page.png", "type": "output"}]}}}
    built = client.post(base + "/lettered", json={"page": 1})
    assert built.status_code == 200
    record = built.json["lettered"]
    assert record["page"] == 1 and record["warnings"] == [] and len(record["panels"]) == 3
    assert [(b["panel"], b["type"]) for b in record["bubbles"]] == [(1, "narration"), (2, "speech"), (2, "sfx")]
    image = Image.open(io.BytesIO(client.get(record["url"]).data))
    assert image.size == (800, 1200) and image.getpixel((200, 1100)) == (0, 0, 255)
    listing = client.get(base + "/render").json
    assert listing["lettered"][0]["stale"] is False and listing["lettered"][0]["url"] == record["url"]

    line = dict(edited.json["pages"][0]["panels"][1]["dialogue"][0], pos=[0.2, 0.8])
    moved = client.post(base + "/edit", json={"op": "update", "page": 1, "panel": 2, "dialogue": [line]})
    assert moved.json["pages"][0]["panels"][1]["dialogue"] == [dict(line, speaker="Maya")]
    jobs = {j["key"]: j for j in client.get(base + "/render").json["jobs"]}
    assert jobs["p01"]["stale"] is False
    assert client.get(base + "/render").json["lettered"][0]["stale"] is True
    rebuilt = client.post(base + "/lettered", json={"page": 1}).json["lettered"]
    assert rebuilt["bubbles"][1]["panel"] == 2 and rebuilt["bubbles"][1]["y"] > record["bubbles"][1]["y"]
    assert rebuilt["bubbles"][1]["x"] < record["bubbles"][1]["x"]

    client.post(base + "/edit", json={"op": "reroll", "page": 1, "panel": 3})
    assert {j["key"]: j for j in client.get(base + "/render").json["jobs"]}["p01"]["stale"] is True
    rebuilt = client.post(base + "/lettered", json={"page": 1}).json["lettered"]
    assert rebuilt["warnings"] == ["Panel 3 uses a render made before its last edit."]
    client.post(base + "/edit", json={"op": "insert", "page": 1, "panel": 3})
    assert "Render panels 1, 2, 3, 4" in client.post(base + "/lettered", json={"page": 1}).json["error"]
    assert client.post(base + "/lettered", json={"page": 1, "panel": 1}).status_code == 400
    archive = zipfile.ZipFile(io.BytesIO(client.get(base + "/export?format=zip").data))
    assert "lettered/page_01.png" in archive.namelist()
    assert any(n.startswith("comfyui/input/storyteller-demo-maya-") for n in archive.namelist())
