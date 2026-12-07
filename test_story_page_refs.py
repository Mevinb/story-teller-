import json

import pytest

from pipeline import manga
from pipeline.story_page_refs import prepare_page, resolve_reference


def project(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"characters": {"Asin": {}, "the assistant": {}, "Sara": {}}}))
    folder = tmp_path / "story_pages" / "charecters"
    folder.mkdir(parents=True)
    return folder


def page(*names, prompt="A photographic page in a quiet room."):
    return {"prompt": prompt, "references": [{"name": name} for name in names]}


def test_local_folder_aliases_attach_without_changing_cast_or_source(tmp_path):
    folder = project(tmp_path)
    for name in ("asin.png", "assistant.png"):
        (folder / name).write_bytes(b"example-image-fixture")
    before = (tmp_path / "state.json").read_bytes()
    result = prepare_page(str(tmp_path), page("Asin", "the assistant"))
    assert [ref["name"] for ref in result["references"]] == ["Asin", "the assistant"]
    assert [ref["image"] for ref in result["references"]] == [1, 2]
    assert "Image 1 = Asin; Image 2 = the assistant" in result["prompt"]
    assert "IDENTITY REFERENCES" in result["prompt"] and "NEW photographic" in result["prompt"]
    assert (tmp_path / "state.json").read_bytes() == before and not (tmp_path / "manga" / "cast.json").exists()


def test_registered_reference_is_preferred_to_local_folder(tmp_path):
    folder = project(tmp_path)
    (folder / "asin.png").write_bytes(b"old")
    canonical = tmp_path / "manga" / "refs" / "selected.png"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"selected")
    entry = manga._blank("Asin")
    entry["reference"] = "refs/selected.png"
    manga._save_cast(str(tmp_path), {"Asin": entry})
    assert resolve_reference(str(tmp_path), "Asin")[0] == canonical


def test_missing_attachments_are_reported_and_actual_indices_replace_old_mapping(tmp_path):
    folder = project(tmp_path)
    (folder / "assistant.png").write_bytes(b"image")
    value = page("Asin", "the assistant", prompt="Character references: Image 1 = Asin; Image 2 = the assistant.\n\nMatch each character's visible identity to the mapped reference image.\n\nA photographic page in a quiet room.")
    result = prepare_page(str(tmp_path), value)
    assert result["missing"] == ["Asin"]
    assert "Image 1 = the assistant" in result["prompt"] and "Image 2" not in result["prompt"]
    assert "A photographic page in a quiet room." in result["prompt"]
    assert "Image 2 = the assistant" in value["prompt"]


def test_reference_symlinks_cannot_read_files_outside_project(tmp_path):
    folder = project(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "-outside.png")
    outside.write_bytes(b"private data")
    (folder / "asin.png").symlink_to(outside)
    assert prepare_page(str(tmp_path), page("Asin"))["references"] == []


@pytest.mark.parametrize("description,expected", [("Four-year-old Sara stands by the window.", "sara_4.png"),
                                                   ("Sara, age 4, holds a book.", "sara_4.png"),
                                                   ("College-aged Sara reads a letter.", "sara_18.png"),
                                                   ("Sara, age 18, waits at the station.", "sara_18.png"),
                                                   ("Sara waits at the station.", None)])
def test_age_specific_references_never_silently_substitute_adult_for_child(tmp_path, description, expected):
    folder = project(tmp_path)
    for age in (4, 18):
        (folder / f"sara_{age}.png").write_bytes(b"image")
    result = prepare_page(str(tmp_path), page("Sara", prompt=description))
    if expected:
        assert result["references"][0]["path"].endswith(expected)
    else:
        assert result["missing"] == ["Sara"] and result["warnings"]


def test_attachment_limit_and_duplicate_names_have_unambiguous_mapping(tmp_path):
    folder = project(tmp_path)
    names = [f"Person {index}" for index in range(18)]
    for index in range(18):
        (folder / f"person_{index}.png").write_bytes(b"image")
    result = prepare_page(str(tmp_path), page(*names, names[0]))
    assert len(result["references"]) == 16 and len(result["missing"]) == 2
    assert len(set(ref["name"] for ref in result["references"])) == 16


def test_generated_registry_reference_is_reused_and_refreshes_after_file_replacement(tmp_path):
    folder = project(tmp_path)
    first = folder / "maya-generated.png"
    first.write_bytes(b"first")
    registry = folder / "characters.json"
    record = {"name": "Maya", "variant": "default", "origin": "generated", "status": "ready", "file": first.name}
    registry.write_text(json.dumps({"characters": {"maya__default": record}}))
    assert prepare_page(str(tmp_path), page("Maya"))["references"][0]["path"] == str(first.resolve())
    second = folder / "maya-replacement.png"
    second.write_bytes(b"second")
    record["file"] = second.name
    registry.write_text(json.dumps({"characters": {"maya__default": record}}))
    assert prepare_page(str(tmp_path), page("Maya"))["references"][0]["path"] == str(second.resolve())


def test_generated_reference_registry_cannot_attach_outside_character_folder(tmp_path):
    folder = project(tmp_path)
    (tmp_path / "outside.png").write_bytes(b"not a reference")
    (folder / "characters.json").write_text(json.dumps({"characters": {"maya__default": {
        "name": "Maya", "variant": "default", "origin": "generated", "status": "ready", "file": "../../outside.png"}}}))
    assert not prepare_page(str(tmp_path), page("Maya"))["references"]


def test_age_variants_resolve_from_exact_source_scene_without_changing_page_prose(tmp_path):
    folder = project(tmp_path)
    for age in (4, 18):
        (folder / f"sara_{age}.png").write_bytes(b"image")
    chapters = tmp_path / "chapters"
    chapters.mkdir()
    (chapters / "chapter_001.md").write_text('# Chapter 1\n\nFour-year-old Sara holds a book.\n\n* * *\n\nCollege-aged Sara waits for her train.')
    first = dict(page("Sara", prompt="Sara holds a book."), chapter=1, scene=1)
    second = dict(page("Sara", prompt="Sara waits for her train."), chapter=1, scene=2)
    assert prepare_page(str(tmp_path), first)["references"][0]["path"].endswith("sara_4.png")
    assert prepare_page(str(tmp_path), second)["references"][0]["path"].endswith("sara_18.png")
    assert first["prompt"] == "Sara holds a book."


def test_generated_age_variants_recognize_aged_wording(tmp_path):
    folder = project(tmp_path)
    records = {}
    for age in (14, 30):
        file = f"maya-{age}.png"
        (folder / file).write_bytes(b"image")
        records[str(age)] = {"name": "Maya", "variant": f"age_{age}", "origin": "generated", "status": "ready", "file": file}
    (folder / "characters.json").write_text(json.dumps({"characters": records}))
    result = prepare_page(str(tmp_path), page("Maya", prompt="Maya, aged 14, reads a book."))
    assert result["references"][0]["path"].endswith("maya-14.png")


def test_reviewed_young_child_stage_requires_its_own_reference_not_age4_or18(tmp_path):
    folder = project(tmp_path)
    for age in (4, 18):
        (folder / f"sara_{age}.png").write_bytes(b"image")
    value = dict(page("Sara"), character_stages={"Sara": "young_child"})
    prepared = prepare_page(str(tmp_path), value)
    assert not prepared["references"] and prepared["missing"] == ["Sara"]
    assert "very young child" in prepared["prompt"] and "exact age is not specified" in prepared["prompt"]
    generated = folder / "sara-young-child.png"
    generated.write_bytes(b"image")
    (folder / "characters.json").write_text(json.dumps({"characters": {"sara__young_child": {
        "name": "Sara", "variant": "young_child", "origin": "generated", "status": "ready", "file": generated.name}}}))
    assert prepare_page(str(tmp_path), value)["references"][0]["path"] == str(generated.resolve())
