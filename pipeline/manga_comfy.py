"""ComfyUI workflows for manga storyboards, plus render job and lettered page records.

Workflows are ComfyUI API-format graphs, so they can be queued over HTTP or dragged
into the ComfyUI editor. Two engines:
  * NoobAI-XL (core nodes only): identity from per-character LoRAs on the cast sheet;
  * Qwen Image 2.1: identity from the cast sheet reference images, passed to
    ``TextEncodeQwenImage21`` as ``<imageN>`` slots (GGUF models need ComfyUI-GGUF).
No speech bubbles are drawn into the images; ``pipeline.manga_letter`` letters pages.
"""
import hashlib
import json
import math
import os
import re
import tempfile
import activity
import threading
import time

from pipeline import manga, manga_letter
from pipeline.comfy_client import ComfyError
from pipeline.manga_render import (SAFETY_NEGATIVE, _ANGLE_TEXT, _SHOT_TEXT, _closing, _colour, _identity_text,
                                   _page_rating, _panel_body, _phrases, flatten, layout, panel_tags)

NOOB_QUALITY = "masterpiece, best quality, newest, absurdres, highres"
NOOB_RATING = "safe"
NOOB_NEGATIVE = ("worst quality, old, early, low quality, lowres, signature, username, logo, bad hands, mutated hands, "
                 "mammal, anthro, furry, ambiguous form, feral, semi-anthro")
NO_LETTERING = "text, speech bubble"
QWEN_NEGATIVE = "white border, letterbox, pillarbox, blank background"
MULTI_LORA_STRENGTH = 0.6
MAX_QWEN_REFERENCES = 10
WHITE = 0xFFFFFF
_LOCK = threading.RLock()
# Loader node -> (key in comfy_client.options(), model input).
MODEL_INPUTS = {"CheckpointLoaderSimple": ("checkpoints", "ckpt_name"), "LoraLoader": ("loras", "lora_name"),
                "UNETLoader": ("unets", "unet_name"), "UnetLoaderGGUF": ("unets", "unet_name"),
                "CLIPLoader": ("clips", "clip_name"), "VAELoader": ("vaes", "vae_name")}
OPTIONAL_NODES = {"UnetLoaderGGUF": "the ComfyUI-GGUF custom nodes (needed for .gguf models)",
                  "TextEncodeQwenImage21": "a ComfyUI version with Qwen Image 2.1 support"}


# ─── Prompt preset ────────────────────────────────────────────────────────────

def prompts(panel, page, cast, style):
    tags, groups = panel_tags(panel, page, cast, style, bubbles=False)
    adult, minor = _page_rating(page, cast, style)
    rating = [] if adult and not minor else _phrases(NOOB_RATING)
    positive = ", ".join(dict.fromkeys(_phrases(NOOB_QUALITY) + rating + tags + _phrases(*groups)))
    safety = [] if adult and not minor else _phrases(SAFETY_NEGATIVE)
    negative = ", ".join(dict.fromkeys(_phrases(NOOB_NEGATIVE, style["negative"]) + safety + _phrases(NO_LETTERING)))
    return positive, negative


def qwen_slots(panel, refs):
    """Characters in this panel that have an uploaded reference, in ``<imageN>`` order."""
    return [c["name"] for c in panel.get("characters") or [] if c["name"] in refs][:MAX_QWEN_REFERENCES]


def _frame_text(size):
    """Qwen pillarboxes wide or tall canvases with white bars unless told to fill the frame."""
    w, h = size
    shape = "wide horizontal" if w / h >= 1.3 else "tall vertical" if h / w >= 1.3 else "nearly square"
    return (f"The panel is a {shape} frame ({w}x{h}): compose the scene for that shape and fill the whole frame edge "
            "to edge with the setting, with no borders, white margins or blank background.")


def qwen_prompts(panel, page, cast, style, refs, size):
    slots = qwen_slots(panel, refs)
    if style.get("photographic") is True:
        return _photographic_qwen_prompts(panel, page, style, slots, size)
    lines = [f"A single manga panel, {_SHOT_TEXT[panel['shot']]}, {_ANGLE_TEXT[panel['angle']]}, {_colour(style)}. "
             f"Art style: {style['art_style']}. {_frame_text(size)}"]
    if slots:
        # Qwen treats <image1> as the picture being edited; without this it extends the reference's backdrop.
        lines.append("Create a completely new illustration; the attached images are character references only, not "
                     "a picture to edit. Do not keep their backgrounds, framing or white space.")
        lines.append("Character references: " + "; ".join(f"<image{i + 1}> is {n}" for i, n in enumerate(slots)) + ". "
                     f"Draw {'each of them' if len(slots) > 1 else slots[0]} with exactly the face, hairstyle, hair "
                     "colour, eye colour, skin tone, body build and distinctive features of their reference image. "
                     "Do not copy clothing or pose from the references.")
        # Qwen tends to keep the reference outfit unless a replacement is named next to the slot.
        wardrobe = page.get("wardrobe") or {}
        outfits = [f"{c['name']} wears {c.get('outfit') or wardrobe[c['name']]} instead of the clothes in "
                   f"<image{slots.index(c['name']) + 1}>" for c in panel.get("characters") or []
                   if c["name"] in slots and (c.get("outfit") or wardrobe.get(c["name"]))]
        if outfits:
            lines.append("; ".join(outfits) + ".")
            if style.get("local_manga"):
                lines.append("The specified scene wardrobe takes priority over all clothing in the reference images. "
                             "Draw the named garments and their colours exactly, preserving the referenced faces and hair.")
    notes = [f"{c['name']}: {_identity_text(cast.get(c['name']) or {})}" for c in panel.get("characters") or []
             if c["name"] not in slots and _identity_text(cast.get(c["name"]) or {})]
    if notes:
        lines.append("Appearance: " + "; ".join(notes) + ".")
    lines.append(_panel_body(panel, page.get("wardrobe") or {}))
    lines.append("Draw no text, speech bubbles, captions or sound effects; keep some calm space near the top of the "
                 "panel for lettering added later. " + _closing(*_page_rating(page, cast, style)))
    adult, minor = _page_rating(page, cast, style)
    safety = [] if adult and not minor else _phrases(SAFETY_NEGATIVE)
    negative = ", ".join(dict.fromkeys(_phrases(style["negative"]) + safety + _phrases(NO_LETTERING, QWEN_NEGATIVE)))
    return "\n".join(lines), negative


def _photographic_qwen_prompts(panel, page, style, slots, size):
    """Opt-in Local manga preset; existing illustrated manga stays unchanged."""
    lines = [f"A single live-action photographic graphic-novel panel, {_SHOT_TEXT[panel['shot']]}, "
             f"{_ANGLE_TEXT[panel['angle']]}. Realistic people, natural skin texture, believable anatomy, "
             f"real fabrics and practical cinematic lighting. {_frame_text(size)}",
             "Create a completely NEW photographic image. The supplied images are identity references, "
             "not an existing panel to edit. Do not copy their backgrounds, poses or costumes.",
             "Every person, including every face, must be a natural live-action human photographed by the same camera. "
             "When an identity reference is illustrated, translate that character into a real human actor with the same "
             "recognizable features, hair and complexion. Recreate faces with natural eyes, realistic facial anatomy "
             "and skin texture; do not trace, paste or retain drawn outlines, painted skin or cel shading from a reference."]
    if slots:
        lines.append("Identity references: " + "; ".join(f"<image{index + 1}> = {name}" for index, name in enumerate(slots)) +
                     ". Preserve each person's recognizable facial identity, hair, skin tone and body build from their own "
                     "reference using real human anatomy and photographic texture. The reference's drawing style is not an identity feature.")
    wardrobe = dict(page.get("wardrobe") or {})
    characters = []
    for actor in panel.get("characters", []):
        current = dict(actor)
        if current.get("visible_region") in ("face", "hands"):
            wardrobe.pop(current["name"], None)
            current["outfit"] = ""
            if current["visible_region"] == "face":
                current.update(pose="", action="")
            else:
                current["expression"] = ""
        elif current.get("coverage"):
            wardrobe.pop(current["name"], None)
            current["outfit"] = ""
            lines.append(f"{current['name']}: visible coverage is {current['coverage']}.")
        outfit = current.get("outfit") or wardrobe.get(current["name"], "")
        if outfit and current["name"] in slots:
            lines.append(f"<image{slots.index(current['name']) + 1}> supplies {current['name']}'s identity only; "
                         f"the scene outfit is {outfit}. Replace the reference clothing completely with these "
                         "garments and colours. The scene outfit takes priority over every garment and neckline "
                         "in the reference; preserve the person's face, hair and body build.")
        characters.append(current)
    lines.append(_panel_body(dict(panel, characters=characters), wardrobe))
    lines.append("Show only the specified ordinary visible moment and framing. Keep faces and hands natural. "
                 "No drawn, cartoon or anime rendering. Draw no text, captions, balloons or sound effects; lettering is added later.")
    negative = ", ".join(_phrases(style.get("negative", ""), SAFETY_NEGATIVE, NO_LETTERING, QWEN_NEGATIVE,
                                 "cartoon, anime, illustration, line art, cel shading, drawn face, painted face, pasted face"))
    return "\n".join(lines), negative


def reference_names(project, cast):
    """ComfyUI input file name for each character with a reference image."""
    return {name: f"storyteller-{project}-{os.path.basename(entry['reference'])}"
            for name, entry in cast.items() if entry.get("reference")}


def panel_loras(panel, cast):
    """LoRAs for the characters in this panel; stacked LoRAs are capped to limit face blending."""
    loras = []
    for char in panel.get("characters") or []:
        lora = (cast.get(char["name"]) or {}).get("lora") or {}
        if lora.get("name") and lora["name"] not in [n for n, _ in loras]:
            loras.append((lora["name"], lora.get("strength", 0.8)))
    if len(loras) > 1:
        loras = [(n, min(s, MULTI_LORA_STRENGTH)) for n, s in loras]
    return loras


def panel_size(width, height):
    """About one megapixel at the box's aspect ratio, in multiples of 64 (SDXL buckets)."""
    aspect = min(3.0, max(1 / 3, width / max(1, height)))
    w = max(512, round(math.sqrt(1024 * 1024 * aspect) / 64) * 64)
    h = max(512, round(math.sqrt(1024 * 1024 / aspect) / 64) * 64)
    return w, h


def _image_inputs(panel):
    """Panel fields that change its picture; lettering-only edits keep renders fresh."""
    return {k: v for k, v in panel.items() if k != "dialogue"}


def panel_seed(panel, style):
    """The panel's rerolled seed, else one derived from its picture content."""
    if "seed" in panel:
        base = panel["seed"]
    else:
        content = json.dumps(_image_inputs(panel), sort_keys=True, ensure_ascii=False)
        base = int(hashlib.sha256(content.encode("utf-8")).hexdigest()[:8], 16)
    return (base + style["comfy"]["seed_offset"]) % 2 ** 32


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def source_hash(page, panel_no=None):
    return content_hash(_image_inputs(page["panels"][panel_no - 1]) if panel_no
                        else [_image_inputs(p) for p in page["panels"]])


# ─── Graph building ──────────────────────────────────────────────────────────

class _Graph:
    def __init__(self):
        self.nodes = {}

    def add(self, class_type, title, **inputs):
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}
        return node_id


def _models(graph, style):
    """Shared loaders for the selected engine: model, clip and vae outputs."""
    comfy = style["comfy"]
    if comfy["engine"] == "qwen":
        unet = comfy["qwen_unet"]
        if unet.lower().endswith(".gguf"):
            loader = graph.add("UnetLoaderGGUF", "Qwen Image 2.1 model", unet_name=unet)
        else:
            loader = graph.add("UNETLoader", "Qwen Image 2.1 model", unet_name=unet, weight_dtype="default")
        clip = graph.add("CLIPLoader", "Qwen Image 2.1 text encoder", clip_name=comfy["qwen_clip"], type="qwen_image",
                         device="default")
        vae = graph.add("VAELoader", "Qwen Image 2.1 VAE", vae_name=comfy["qwen_vae"])
        return {"model": [loader, 0], "clip": [clip, 0], "vae": [vae, 0], "references": {}}
    ckpt = graph.add("CheckpointLoaderSimple", "NoobAI checkpoint", ckpt_name=comfy["checkpoint"])
    return {"model": [ckpt, 0], "clip": [ckpt, 1], "vae": [ckpt, 2]}


def _reference(graph, models, name, refs):
    """One LoadImage per character reference, shared by every panel of the graph."""
    if name not in models["references"]:
        models["references"][name] = [graph.add("LoadImage", f"Reference {name}", image=refs[name]), 0]
    return models["references"][name]


def _panel_image(graph, models, panel, page, cast, style, size, label, refs):
    comfy = style["comfy"]
    if style.get("photographic") is True or style.get("local_manga"):
        aspect = min(2.3, max(1 / 2.3, size[0] / max(1, size[1])))
        resolution = min(1024, max(256, comfy["qwen_resolution"]))
        size = (max(256, round(math.sqrt(resolution ** 2 * aspect) / 64) * 64),
                max(256, round(math.sqrt(resolution ** 2 / aspect) / 64) * 64))
    latent = graph.add("EmptyLatentImage", f"{label} size", width=size[0], height=size[1], batch_size=1)
    if comfy["engine"] == "qwen":
        prompt, negative = qwen_prompts(panel, page, cast, style, refs, size)
        images = {f"images.image_{i + 1}": _reference(graph, models, name, refs)
                  for i, name in enumerate(qwen_slots(panel, refs))}
        encode = graph.add("TextEncodeQwenImage21", f"{label} prompt", clip=models["clip"], prompt=prompt,
                           negative_prompt=negative, vae=models["vae"], resolution=comfy["qwen_resolution"], **images)
        model, pos, neg = models["model"], [encode, 0], [encode, 1]
        steps, cfg, sampler_name, scheduler = (comfy["qwen_steps"], comfy["qwen_cfg"], comfy["qwen_sampler"],
                                               comfy["qwen_scheduler"])
    else:
        model, clip = models["model"], models["clip"]
        for name, strength in panel_loras(panel, cast):
            node = graph.add("LoraLoader", f"{label} LoRA {name}", model=model, clip=clip, lora_name=name,
                             strength_model=strength, strength_clip=strength)
            model, clip = [node, 0], [node, 1]
        positive, negative = prompts(panel, page, cast, style)
        pos = [graph.add("CLIPTextEncode", f"{label} positive", text=positive, clip=clip), 0]
        neg = [graph.add("CLIPTextEncode", f"{label} negative", text=negative, clip=clip), 0]
        steps, cfg, sampler_name, scheduler = comfy["steps"], comfy["cfg"], comfy["sampler"], comfy["scheduler"]
    sampler = graph.add("KSampler", f"{label} sampler", model=model, seed=panel_seed(panel, style), steps=steps,
                        cfg=cfg, sampler_name=sampler_name, scheduler=scheduler,
                        positive=pos, negative=neg, latent_image=[latent, 0], denoise=1.0)
    return [graph.add("VAEDecode", f"{label} decode", samples=[sampler, 0], vae=models["vae"]), 0]


def _page_plan(page, style):
    """Pixel rectangles per panel: page margins and gaps equal the gutter."""
    comfy = style["comfy"]
    width, height, gutter = comfy["page_width"], comfy["page_height"], comfy["gutter"]
    inner_w, inner_h = width - gutter, height - gutter
    rects = []
    for box in layout(page["panels"], style["reading"])["boxes"]:
        x = round(gutter / 2 + box["x"] * inner_w + gutter / 2)
        y = round(gutter / 2 + box["y"] * inner_h + gutter / 2)
        w = max(64, round(box["w"] * inner_w - gutter))
        h = max(64, round(box["h"] * inner_h - gutter))
        rects.append((x, y, w, h))
    return rects


def page_workflow(page, cast, style, prefix, refs=None):
    comfy = style["comfy"]
    border = comfy["border"]
    graph = _Graph()
    models = _models(graph, style)
    canvas = [graph.add("EmptyImage", "Page", width=comfy["page_width"], height=comfy["page_height"], batch_size=1, color=WHITE), 0]
    for i, (panel, (x, y, w, h)) in enumerate(zip(page["panels"], _page_plan(page, style))):
        label = f"Panel {i + 1}"
        if border:
            frame = graph.add("EmptyImage", f"{label} border", width=w, height=h, batch_size=1, color=0)
            canvas = [graph.add("ImageCompositeMasked", f"{label} border placement", destination=canvas, source=[frame, 0],
                                x=x, y=y, resize_source=False), 0]
        inner_w, inner_h = max(16, w - 2 * border), max(16, h - 2 * border)
        image = _panel_image(graph, models, panel, page, cast, style, panel_size(inner_w, inner_h), label, refs or {})
        fitted = graph.add("ImageScale", f"{label} fit", image=image, upscale_method="lanczos",
                           width=inner_w, height=inner_h, crop="center")
        canvas = [graph.add("ImageCompositeMasked", f"{label} placement", destination=canvas, source=[fitted, 0],
                            x=x + border, y=y + border, resize_source=False), 0]
    graph.add("SaveImage", "Save page", images=canvas, filename_prefix=prefix)
    return graph.nodes


def panel_workflow(page, index, cast, style, prefix, refs=None):
    """Single panel at the aspect ratio of its box on the page."""
    graph = _Graph()
    models = _models(graph, style)
    _, _, w, h = _page_plan(page, style)[index - 1]
    image = _panel_image(graph, models, page["panels"][index - 1], page, cast, style, panel_size(w, h),
                         f"Panel {index}", refs or {})
    graph.add("SaveImage", "Save panel", images=image, filename_prefix=prefix)
    return graph.nodes


def prefix(project, chapter, page, panel=None):
    return f"storyteller/{project}/ch{chapter:03d}_p{page:02d}" + (f"_panel{panel}" if panel else "")


def find_page(storyboard, number):
    return next((p for p in flatten(storyboard) if p["number"] == number), None)


def workflow_files(storyboard, cast, style, project, chapter):
    """API-format workflows for every page and panel, keyed by file name."""
    refs = reference_names(project, cast)
    files = {}
    for page in flatten(storyboard):
        n = page["number"]
        files[f"comfyui/page_{n:02d}.json"] = page_workflow(page, cast, style, prefix(project, chapter, n), refs)
        for i in range(1, len(page["panels"]) + 1):
            files[f"comfyui/page_{n:02d}_panel_{i}.json"] = panel_workflow(page, i, cast, style,
                                                                           prefix(project, chapter, n, i), refs)
    return {name: json.dumps(graph, indent=2, ensure_ascii=False) for name, graph in files.items()}


def missing_requirements(workflow, installed):
    """Models and optional nodes the workflow needs that ComfyUI does not report."""
    missing = []
    for node in workflow.values():
        kind, field = MODEL_INPUTS.get(node["class_type"], (None, None))
        if kind and node["inputs"][field] not in installed.get(kind, []) and node["inputs"][field] not in missing:
            missing.append(node["inputs"][field])
    nodes = {n["class_type"] for n in workflow.values()}
    return missing + [OPTIONAL_NODES[n] for n in sorted(nodes & set(OPTIONAL_NODES)) if n not in installed.get("nodes", [])]


def reference_uploads(workflow, project, cast, manga_dir):
    """(ComfyUI input name, local path) for every reference image the workflow loads."""
    names = {comfy_name: os.path.join(manga_dir, cast[name]["reference"])
             for name, comfy_name in reference_names(project, cast).items()}
    loaded = {n["inputs"]["image"] for n in workflow.values() if n["class_type"] == "LoadImage"}
    return [(name, names[name]) for name in sorted(loaded) if name in names and os.path.isfile(names[name])]


def build_workflow(project, chapter, page, panel, cast, style):
    """Workflow for one page (``panel`` None) or one of its panels."""
    name, refs = prefix(project, chapter, page["number"], panel), reference_names(project, cast)
    if panel:
        return panel_workflow(page, panel, cast, style, name, refs)
    return page_workflow(page, cast, style, name, refs)


def queue_render(project, project_dir, text, chapter, page, panel, client):
    """Check models, upload references and queue one page or panel; returns the job record.

    Raises ComfyError when ComfyUI lacks something or rejects the workflow, OSError when unreachable.
    """
    cast, style = manga.read_cast(project_dir), manga.read_style(project_dir)
    workflow = build_workflow(project, chapter, page, panel, cast, style)
    missing = missing_requirements(workflow, client.options())
    if missing:
        raise ComfyError("ComfyUI does not have: " + ", ".join(missing))
    for comfy_name, path in reference_uploads(workflow, project, cast, manga._dir(project_dir)):
        with open(path, "rb") as f:
            client.upload_image(comfy_name, f.read())
    job = record_job(project_dir, text, page, panel, client.queue_prompt(workflow), style)
    activity.external("render:" + job["prompt_id"], project=project, title=f"Render page {page['number']}" + (f", panel {panel}" if panel else ""),
                      status="queued", message=f"Queued chapter {chapter}, page {page['number']} in ComfyUI",
                      details={"chapter": chapter, "page": page["number"], "panel": panel,
                               "chapter_path": os.path.join(project_dir, "chapters", f"chapter_{chapter:03d}.md"),
                               "prompt_id": job["prompt_id"]})
    return job


# ─── Render jobs ─────────────────────────────────────────────────────────────

def job_key(page, panel=None):
    return f"p{page:02d}" + (f"_panel{panel}" if panel else "")


def _records_path(project_dir, text):
    return manga._dir(project_dir, "renders", manga.digest(text) + ".json")


def read_jobs(project_dir, text):
    return manga._read_json(_records_path(project_dir, text), {})


def _save_jobs(project_dir, text, jobs):
    manga._write_json(_records_path(project_dir, text), jobs)


def record_job(project_dir, text, page, panel, prompt_id, style):
    """Track a queued render. Page jobs remember per-panel sources and rectangles so single
    panels can later be cut from them when lettering."""
    with _LOCK:
        jobs = read_jobs(project_dir, text)
        key = job_key(page["number"], panel)
        jobs[key] = {"key": key, "page": page["number"], "panel": panel, "prompt_id": prompt_id, "status": "queued",
                     "error": "", "file": (jobs.get(key) or {}).get("file", ""), "source": source_hash(page, panel),
                     "queued_at": time.time()}
        if not panel:
            jobs[key].update(panels=[source_hash(page, i + 1) for i in range(len(page["panels"]))],
                             rects=[list(r) for r in _page_plan(page, style)])
        _save_jobs(project_dir, text, jobs)
        return jobs[key]


def render_file_ok(name):
    return bool(re.fullmatch(r"[0-9a-f]{64}_p[0-9]{2}(_panel[0-9]|_lettered)?\.(png|jpg)", name))


def refresh_jobs(project_dir, text, client):
    """Advance queued/running jobs from ComfyUI history and copy finished images locally."""
    with _LOCK:
        jobs = read_jobs(project_dir, text)
        pending = [j for j in jobs.values() if j["status"] in ("queued", "running")]
        if not pending:
            return jobs, True
        try:
            running, waiting = client.queue_ids()
            for job in pending:
                entry = client.history(job["prompt_id"])
                if entry is None:
                    if job["prompt_id"] in running:
                        job["status"] = "running"
                    elif job["prompt_id"] not in waiting:
                        job.update(status="failed", error="ComfyUI no longer has this job (was it restarted?). Render again.")
                    continue
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    messages = [m[1].get("exception_message", "") for m in status.get("messages") or []
                                if isinstance(m, list) and len(m) > 1 and m[0] == "execution_error" and isinstance(m[1], dict)]
                    error = " ".join(messages) or "ComfyUI reported an error."
                    if re.search(r"out of memory|exceed allowed memory", error, re.IGNORECASE):
                        error = ("ComfyUI ran out of GPU memory. Render again (it usually succeeds once models are "
                                 "reloaded), render single panels, or start ComfyUI with --reserve-vram 1. " + error)
                    job.update(status="failed", error=error[:300])
                    continue
                images = [img for out in (entry.get("outputs") or {}).values() for img in out.get("images") or []
                          if img.get("type") == "output"]
                if not images:
                    job.update(status="failed", error="ComfyUI finished without saving an image.")
                    continue
                data = client.fetch(images[-1])
                kind = manga.image_type(data)
                if not kind or kind[0] == "webp":
                    job.update(status="failed", error="ComfyUI returned an unreadable image.")
                    continue
                name = f"{manga.digest(text)}_{job['key']}.{kind[0]}"
                path = manga._dir(project_dir, "renders", name)
                fd, temp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(temp, path)
                if job["file"] and job["file"] != name:
                    manga._unlink(manga._dir(project_dir, "renders", job["file"]))
                job.update(status="done", error="", file=name, finished_at=time.time())
            reachable = True
        except OSError:
            reachable = False
        _save_jobs(project_dir, text, jobs)
        return jobs, reachable


# ─── Lettered pages ──────────────────────────────────────────────────────────

def _lettered_path(project_dir, text):
    return manga._dir(project_dir, "renders", manga.digest(text) + ".lettered.json")


def read_lettered(project_dir, text):
    return manga._read_json(_lettered_path(project_dir, text), {})


def panel_sources(project_dir, text, page, style, jobs):
    """Best finished image per panel: its own render, else its area of a page render with the
    same layout. Fresh renders win over stale ones, then newer over older.

    Returns a list of (path, crop rect or None, fresh, finished_at) or None per panel.
    """
    rects = [list(r) for r in _page_plan(page, style)]
    page_job = jobs.get(job_key(page["number"])) or {}
    page_ok = page_job.get("file") and page_job.get("rects") == rects
    sources = []
    for i in range(len(page["panels"])):
        current, options = source_hash(page, i + 1), []
        job = jobs.get(job_key(page["number"], i + 1)) or {}
        if job.get("file"):
            options.append((manga._dir(project_dir, "renders", job["file"]), None,
                            job["status"] == "done" and job["source"] == current, job.get("finished_at", 0)))
        if page_ok:
            fresh = page_job["status"] == "done" and (page_job.get("panels") or [])[i:i + 1] == [current]
            options.append((manga._dir(project_dir, "renders", page_job["file"]), rects[i], fresh,
                            page_job.get("finished_at", 0)))
        options = [o for o in options if os.path.isfile(o[0])]
        sources.append(max(options, key=lambda o: (o[2], o[3])) if options else None)
    return sources


def _build_source(page, style, sources):
    return content_hash({"panels": page["panels"], "sources": [s and [os.path.basename(s[0]), s[3]] for s in sources],
                         "letter": [style["letter_font"], style["letter_size"], style["reading"]]})


def build_lettered(project_dir, text, page, style):
    """Assemble one page from finished renders, letter it and store the PNG. Raises ValueError
    when a panel has no finished render yet."""
    with _LOCK:
        jobs = read_jobs(project_dir, text)
        sources = panel_sources(project_dir, text, page, style, jobs)
        missing = [str(i + 1) for i, s in enumerate(sources) if s is None]
        if missing:
            raise ValueError(f"Render panel{'s' if len(missing) > 1 else ''} {', '.join(missing)} "
                             "(or the whole page) before lettering it.")
        comfy, rects = style["comfy"], _page_plan(page, style)
        canvas = manga_letter.compose((comfy["page_width"], comfy["page_height"]), comfy["border"], rects,
                                      [(s[0], s[1]) for s in sources])
        border = comfy["border"]
        inner = [(x + border, y + border, max(1, w - 2 * border), max(1, h - 2 * border)) for x, y, w, h in rects]
        bubbles, warnings = manga_letter.letter(canvas, page["panels"], inner, style)
        warnings += [f"Panel {i + 1} uses a render made before its last edit." for i, s in enumerate(sources) if not s[2]]
        name = f"{manga.digest(text)}_{job_key(page['number'])}_lettered.png"
        path = manga._dir(project_dir, "renders", name)
        fd, temp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(manga_letter.png(canvas))
        os.replace(temp, path)
        records = read_lettered(project_dir, text)
        records[str(page["number"])] = {
            "page": page["number"], "file": name, "built_at": time.time(), "warnings": warnings, "bubbles": bubbles,
            "panels": [{"x": round(x / comfy["page_width"], 4), "y": round(y / comfy["page_height"], 4),
                        "w": round(w / comfy["page_width"], 4), "h": round(h / comfy["page_height"], 4)}
                       for x, y, w, h in inner],
            "source": _build_source(page, style, sources)}
        manga._write_json(_lettered_path(project_dir, text), records)
        from pipeline import manga_library
        manga_library.publish_generated(project_dir)
        return records[str(page["number"])]


def lettered_stale(project_dir, text, page, style, record, jobs):
    """True when edits, newer renders or lettering settings would change the built page."""
    return record.get("source") != _build_source(page, style, panel_sources(project_dir, text, page, style, jobs))
