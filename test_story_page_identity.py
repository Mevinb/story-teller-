import copy
import hashlib
import json

import pytest

from pipeline import manga
from pipeline import story_page_identity as identity
from pipeline.story_page_refs import resolve_reference


def project(tmp_path, characters=None):
    characters = characters or {
        "Asin": {}, "John": {}, "Melizza": {}, "Rajan": {}, "the distributor": {},
        "the assistant": {"aliases": ["Assistant", "Him"]},
        "the plant manager": {"aliases": ["Manager"]}, "Asin's parents": {},
    }
    (tmp_path / "state.json").write_text(json.dumps({"characters": characters}))
    (tmp_path / "chapters").mkdir()
    return tmp_path


def manifest(root, value=None, *, top_level=False):
    value = value if value is not None else {
        "narration": {"pronoun": "you", "character": "Asin", "instruction": "The second-person viewpoint is Asin."},
        "roles": [{"name": "John", "chapters": [3, 4, 5, 6], "aliases": ["Father", "the father"], "note": "John is the source identity in this chapter."}],
        "scenes": {"4:1": {"present": ["Asin", "John"], "mentioned": ["Melizza"], "note": "Melizza is away; her home is only the location."}},
    }
    path = root / "identity_map.json" if top_level else root / "story_pages" / "identity_map.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value))
    return value


def source_context(root, *, chapter=4, index=0, scene=None, text=None):
    text = text or "You wait at Melizza's house with John. Melizza is away."
    cast = identity.read_cast(root, [(chapter, text)])
    return cast, identity.build_context(root, chapter, index, scene or text, text, cast)


def storyboard(*names, speaker="", description="John waits quietly.", extras="", dialogue="A quiet moment."):
    return {"wardrobe": {}, "pages": [{"panels": [{"description": description, "extras": extras,
            "characters": [{"name": name} for name in names],
            "dialogue": [{"speaker": speaker, "text": dialogue}]}]}]}


def test_source_verified_karan_is_added_only_to_render_cast(tmp_path):
    root = project(tmp_path)
    folder = root / "story_pages/charecters"
    folder.mkdir(parents=True)
    for file in ("karan.png", "assistant.png", "sara_4.png", "asin-legacy.png", "image(20261008-170119).png", "priest.png"):
        (folder / file).write_bytes(b"provided reference")
    text = "Karan waits. Karan reads a letter. Assistant arrives. Sara is four. Asin Legacy and Priest are labels."
    (root / "chapters/chapter_016.md").write_text(text)
    before = (root / "state.json").read_bytes()
    files_before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
    cast = identity.read_cast(root)
    assert set(cast) - set(manga.read_cast(root)) == {"Karan"}
    assert cast["Karan"] == manga._blank("Karan")
    assert "Karan" not in manga.read_cast(root)
    assert (root / "state.json").read_bytes() == before
    assert not (root / "manga/cast.json").exists()
    assert sorted(str(path.relative_to(root)) for path in root.rglob("*")) == files_before


@pytest.mark.parametrize("text", ["Shankaran waits.", "Karanose is a word.", "karan waits."])
def test_reference_discovery_requires_a_whole_case_preserving_source_name(tmp_path, text):
    root = project(tmp_path)
    folder = root / "story_pages/charecters"
    folder.mkdir(parents=True)
    (folder / "karan.png").write_bytes(b"image")
    assert "Karan" not in identity.read_cast(root, [(16, text)])


def test_reviewed_source_character_still_needs_actual_source_and_local_reference(tmp_path):
    root = project(tmp_path)
    folder = root / "story_pages/charecters"
    folder.mkdir(parents=True)
    (folder / "karan.png").write_bytes(b"image")
    manifest(root, {"source_characters": {"Karan": {"reference": "karan.png"}}}, top_level=True)
    assert "Karan" not in identity.read_cast(root, [(16, "John reads.")])
    assert "Karan" in identity.read_cast(root, [(16, "Karan reads.")])


def test_scoped_map_rejects_global_rajan_and_keeps_pov_explicit(tmp_path):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    assert context["allowed_names"] == ["Asin", "John"]
    assert "Melizza" in context["chapter_names"] and context["mentioned_names"] == ["Melizza"]
    assert "second-person" in context["note"]
    assert "you" not in {_key.casefold() for _key in context["aliases"]}
    for name in ("Rajan", "Jon", "Him", "You"):
        with pytest.raises(ValueError, match="^Scene character identity"):
            identity.normalize_and_validate(storyboard(name), cast, context)


def test_exact_alias_fields_normalize_without_substituting_any_prose(tmp_path):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    raw = storyboard("the father", speaker="Father", description="John waits in Melizza’s house.")
    raw["wardrobe"] = {"Father": "coat", "Rajan": "historical outfit", "Asin’s parents": "historical clothes"}
    before = copy.deepcopy(raw)
    value = identity.normalize_and_validate(raw, cast, context)
    panel = value["pages"][0]["panels"][0]
    assert panel["characters"][0]["name"] == panel["dialogue"][0]["speaker"] == "John"
    assert value["wardrobe"] == {"John": "coat", "Rajan": "historical outfit", "Asin's parents": "historical clothes"}
    assert panel["description"] == before["pages"][0]["panels"][0]["description"]
    assert raw == before


@pytest.mark.parametrize("description", ["Melizza sits next to John.", "Melizza’s face is visible.", "A close-up of Melizza.", "John and Melizza wait together."])
def test_mentioned_only_characters_cannot_be_depicted_in_description(tmp_path, description):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    with pytest.raises(ValueError, match="^Scene character identity"):
        identity.normalize_and_validate(storyboard("John", description=description), cast, context)


@pytest.mark.parametrize("description", ["John waits at Melizza’s house.", "Melizza’s husband waits by the door.", "John remembers Melizza.", "Melizza is away; John waits quietly."])
def test_property_and_relation_locators_or_citations_do_not_show_the_owner(tmp_path, description):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    raw = storyboard("John", description=description, dialogue="Melizza sent the letter.")
    assert identity.normalize_and_validate(raw, cast, context) == raw


@pytest.mark.parametrize("field", ["description", "extras", "dialogue"])
def test_out_of_chapter_names_in_visible_text_are_not_silently_retained(tmp_path, field):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    values = {"description": "John waits.", "extras": "", "dialogue": "A quiet moment."}
    values[field] = "Rajan’s face beside a PRIVATE SOURCE MARKER."
    with pytest.raises(ValueError, match="^Scene character identity") as error:
        identity.normalize_and_validate(storyboard("John", **values), cast, context)
    assert "Rajan" not in str(error.value) and "PRIVATE" not in str(error.value)


def test_offscreen_speaker_and_named_extra_are_rejected(tmp_path):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    for raw in (storyboard("John", speaker="Melizza"), storyboard("John", speaker="Unknown"), storyboard("John", extras="Melizza")):
        with pytest.raises(ValueError, match="^Scene character identity"):
            identity.normalize_and_validate(raw, cast, context)


def test_pronoun_only_generic_stories_keep_their_cast_fallback(tmp_path):
    root = project(tmp_path, {"Maya": {}, "Ben": {}})
    text = "She sits by the door. He hands her a letter."
    cast, context = source_context(root, text=text)
    assert not context["hard_source_guard"]
    assert set(context["allowed_names"]) == {"Maya", "Ben"}
    raw = storyboard("Maya", "Ben", speaker="Maya", description="Maya sits beside Ben.")
    assert identity.normalize_and_validate(raw, cast, context) == raw


def test_known_alias_normalization_without_map_excludes_pronouns_and_ambiguity(tmp_path):
    root = project(tmp_path, {"the assistant": {"aliases": ["Assistant", "Him", "Doc"]}, "John": {"aliases": ["Doc"]}})
    cast, context = source_context(root, text="The Assistant waits beside John.")
    raw = storyboard("Assistant", speaker="Assistant", description="The Assistant waits.")
    assert identity.normalize_and_validate(raw, cast, context)["pages"][0]["panels"][0]["characters"][0]["name"] == "the assistant"
    for name in ("Doc", "Him", "Jon"):
        with pytest.raises(ValueError, match="^Scene character identity"):
            identity.normalize_and_validate(storyboard(name), cast, context)


def test_reviewed_role_scopes_suppress_state_aliases_in_other_chapters(tmp_path):
    root = project(tmp_path)
    manifest(root, {"narration": {"pronoun": "you", "character": "Asin"},
                    "roles": [{"name": "the plant manager", "chapters": [37, 38, 39], "aliases": ["Manager"]}]})
    cast, early = source_context(root, chapter=20, text="You speak to a corporate Manager.")
    assert "the plant manager" not in early["allowed_names"] and "Manager" not in early["aliases"]
    with pytest.raises(ValueError, match="^Scene character identity"):
        identity.normalize_and_validate(storyboard("Manager"), cast, early)
    _, later = source_context(root, chapter=37, text="You speak to the Manager.")
    assert later["aliases"]["Manager"] == "the plant manager"
    assert identity.normalize_and_validate(storyboard("Manager", description="The Manager waits."), cast, later)["pages"][0]["panels"][0]["characters"][0]["name"] == "the plant manager"


def test_different_chapter_identity_is_never_a_global_rajan_rename(tmp_path):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root, chapter=18, text="You talk with the distributor.")
    assert "the distributor" in context["allowed_names"] and "John" not in context["allowed_names"]
    for name in ("Rajan", "Father"):
        with pytest.raises(ValueError, match="^Scene character identity"):
            identity.normalize_and_validate(storyboard(name), cast, context)


def test_scene_index_is_zero_based_and_empty_present_list_requires_setting_frames(tmp_path):
    root = project(tmp_path)
    manifest(root, {"scenes": {"4:1": {"present": [], "mentioned": ["John"]}}})
    cast, first = source_context(root, text="John waits at home.")
    assert first["allowed_names"] == []
    assert identity.normalize_and_validate(storyboard(description="An empty room."), cast, first)
    with pytest.raises(ValueError, match="^Scene character identity"):
        identity.normalize_and_validate(storyboard("John"), cast, first)
    _, second = source_context(root, index=1, text="John waits at home.")
    assert second["allowed_names"] == ["John"]


def test_source_and_reference_symlinks_cannot_introduce_an_outside_identity(tmp_path):
    root = project(tmp_path)
    folder = root / "story_pages/charecters"
    folder.mkdir(parents=True)
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (outside / "karan.png").write_bytes(b"private")
    (outside / "chapter.md").write_text("Karan waits.")
    (folder / "karan.png").symlink_to(outside / "karan.png")
    assert "Karan" not in identity.read_cast(root, [(16, "Karan waits.")])
    (folder / "karan.png").unlink()
    (folder / "karan.png").write_bytes(b"local")
    (root / "chapters/chapter_016.md").symlink_to(outside / "chapter.md")
    assert "Karan" not in identity.read_cast(root)


def test_manifest_traversal_and_symlinks_are_not_read_as_reviewed_identity_data(tmp_path):
    root = project(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "-map.json")
    outside.write_text(json.dumps({"narration": {"character": "Rajan"}}))
    (root / "identity_map.json").symlink_to(outside)
    with pytest.raises(ValueError, match="^Scene character identity metadata must use local"):
        identity.read_cast(root)
    with pytest.raises(ValueError, match="^Scene character identity metadata must use local"):
        identity.build_context(root, 4, 0, "John waits.", "John waits.", manga.read_cast(root))


def test_reviewed_name_does_not_attach_a_reference_path_outside_the_flat_directory(tmp_path):
    root = project(tmp_path)
    (root / "story_pages").mkdir()
    (root / "story_pages/karan.png").write_bytes(b"private")
    manifest(root, {"source_characters": {"Karan": {"reference": "../karan.png"}}})
    cast = identity.read_cast(root, [(16, "Karan waits.")])
    assert cast["Karan"] == manga._blank("Karan")
    assert resolve_reference(root, "Karan")[0] is None
    assert not (root / "manga/cast.json").exists()


def test_cache_signature_is_none_for_no_bindings_or_only_pronouns(tmp_path):
    root = project(tmp_path, {"Maya": {"aliases": ["She", "Her", "you", "I", "Maya"]}})
    assert identity.cache_signature(root) is None
    manifest(root, {"roles": [], "scenes": {}, "narration": {}, "source_characters": {}})
    assert identity.cache_signature(root) is None
    cast, context = source_context(root, text="She reads a letter.")
    assert context["mapped"] is False and context["allowed_names"] == ["Maya"]


def test_cache_signature_tracks_alias_and_reviewed_binding_changes_without_writes(tmp_path):
    root = project(tmp_path, {"John": {"aliases": ["Father"]}})
    original = (root / "state.json").read_bytes()
    first = identity.cache_signature(root)
    assert first and len(first) == 64
    assert identity.cache_signature(root) == first
    assert (root / "state.json").read_bytes() == original
    (root / "state.json").write_text(json.dumps({"characters": {"John": {"aliases": ["Dad"]}}}))
    second = identity.cache_signature(root)
    assert second != first
    value = {"roles": [{"name": "John", "chapters": [4], "aliases": ["Father"]}]}
    manifest(root, value)
    third = identity.cache_signature(root)
    assert third != second
    value["roles"][0]["chapters"] = [5]
    manifest(root, value)
    assert identity.cache_signature(root) != third
    assert not (root / "manga").exists()


def test_curly_apostrophe_names_are_exact_punctuation_variants(tmp_path):
    root = project(tmp_path)
    cast, context = source_context(root, text="Asin’s parents wait beside John.")
    value = identity.normalize_and_validate(storyboard("Asin’s parents", description="Asin’s parents wait."), cast, context)
    assert value["pages"][0]["panels"][0]["characters"][0]["name"] == "Asin's parents"


def test_reviewed_source_names_do_not_need_images_but_still_require_source_proof(tmp_path):
    root = project(tmp_path)
    manifest(root, {"source_characters": {
        "Volkov": {"role": "client principal"},
        "Keller": {"role": "town-hall contact"},
        "Meier": {"role": "builder"},
        "Invented": {"role": "not in source"},
    }})
    before = (root / "state.json").read_bytes()
    cast = identity.read_cast(root, [(21, "Volkov reads a letter."), (42, "Keller speaks with Meier.")])
    assert set(cast) - set(manga.read_cast(root)) == {"Volkov", "Keller", "Meier"}
    assert all(cast[name] == manga._blank(name) for name in ("Volkov", "Keller", "Meier"))
    assert "Invented" not in cast and not (root / "story_pages/charecters").exists()
    assert (root / "state.json").read_bytes() == before
    assert not (root / "manga/cast.json").exists()


@pytest.mark.parametrize("text", ["Volkovich arrives.", "volkov arrives.", "John arrives."])
def test_source_only_reviewed_name_requires_whole_capitalized_source_match(tmp_path, text):
    root = project(tmp_path)
    manifest(root, {"source_characters": {"Volkov": {"role": "client principal"}}})
    assert "Volkov" not in identity.read_cast(root, [(21, text)])


def stage_manifest(root, text, stage, **other_stages):
    value = {"scenes": {"4:1": {
        "present": ["Sara"], "mentioned": [],
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "character_stages": {"Sara": stage, **other_stages},
    }}}
    manifest(root, value)
    return value


@pytest.mark.parametrize("stage", ["infant", "young_child", "child", "teen", "adult", "4", "18"])
def test_reviewed_scene_stages_are_source_bound_and_available_in_context(tmp_path, stage):
    root = project(tmp_path, {"Sara": {}})
    text = "Sara waits beside the window."
    (root / "chapters/chapter_004.md").write_text("# Chapter 4\n\n" + text)
    stage_manifest(root, text, stage)
    assert identity.scene_stages(root, 4, 0) == {"Sara": stage}
    assert identity.scene_stages(root, 4, 0, scene_text=text) == {"Sara": stage}
    cast = identity.read_cast(root)
    context = identity.build_context(root, 4, 0, text, text, cast)
    assert context["character_stages"] == {"Sara": stage}
    assert "Sara" in context["note"] and (stage in context["note"] or stage.replace("_", " ") in context["note"])
    assert identity.scene_stages(root, 4, 1) == {}


@pytest.mark.parametrize("stage", ["adult costume", "not specified", "../adult", "4 years old", 18, None])
def test_scene_stage_lookup_ignores_unapproved_stage_values(tmp_path, stage):
    root = project(tmp_path, {"Sara": {}})
    text = "Sara waits beside the window."
    (root / "chapters/chapter_004.md").write_text(text)
    stage_manifest(root, text, stage)
    assert identity.scene_stages(root, 4, 0, scene_text=text) == {}


def test_changed_source_invalidates_scene_stages_and_old_visible_character_override(tmp_path):
    root = project(tmp_path)
    old = "You wait with John. Melizza is away."
    value = manifest(root)
    value["scenes"]["4:1"].update(source_sha256=hashlib.sha256(old.encode()).hexdigest(),
                                    character_stages={"Asin": "adult"})
    manifest(root, value)
    new = "You wait with John and Melizza in the hall."
    (root / "chapters/chapter_004.md").write_text(new)
    cast = identity.read_cast(root)
    old_context = identity.build_context(root, 4, 0, old, old, cast)
    assert old_context["scene_override"] and old_context["allowed_names"] == ["Asin", "John"]
    current = identity.build_context(root, 4, 0, new, new, cast)
    assert not current["scene_override"] and "Melizza" in current["allowed_names"]
    assert current.get("character_stages", {}) == {}
    assert any(word in current["note"].casefold() for word in ("stale", "changed", "ignored", "no longer"))
    assert identity.scene_stages(root, 4, 0) == {}
    assert identity.scene_stages(root, 4, 0, scene_text=new) == {}
    assert identity.scene_stages(root, 4, 0, scene_text=old + "\n") == {}
    assert identity.scene_stages(root, 4, 0, scene_text=old) == {"Asin": "adult"}


def test_source_stage_lookup_does_not_follow_source_symlinks(tmp_path):
    root = project(tmp_path, {"Sara": {}})
    text = "Sara waits beside the window."
    stage_manifest(root, text, "young_child")
    outside = tmp_path.parent / (tmp_path.name + "-stage-source.md")
    outside.write_text(text)
    (root / "chapters/chapter_004.md").symlink_to(outside)
    assert identity.scene_stages(root, 4, 0) == {}


def baby_context(root):
    text = "John checks the baby monitor. The baby is away from this room."
    manifest(root, {"scenes": {"4:1": {"present": ["John"], "mentioned": ["the baby"]}}})
    cast = identity.read_cast(root, [(4, text)])
    return cast, identity.build_context(root, 4, 0, text, text, cast)


@pytest.mark.parametrize("object_name", ["monitor", "bottle", "cot", "crib", "stroller", "clothes", "food", "formula"])
def test_baby_object_names_do_not_put_a_mentioned_only_child_in_the_frame(tmp_path, object_name):
    root = project(tmp_path, {"John": {}, "the baby": {}})
    cast, context = baby_context(root)
    raw = storyboard("John", description=f"John looks at the baby {object_name} beside the desk.")
    assert identity.normalize_and_validate(raw, cast, context) == raw


@pytest.mark.parametrize("description", ["The baby’s face appears on the monitor.", "The baby sits beside John."])
def test_baby_device_exception_does_not_allow_visible_body_or_actions(tmp_path, description):
    root = project(tmp_path, {"John": {}, "the baby": {}})
    cast, context = baby_context(root)
    with pytest.raises(ValueError, match="^Scene character identity"):
        identity.normalize_and_validate(storyboard("John", description=description), cast, context)


@pytest.mark.parametrize("relation", ["husband", "child", "mother"])
def test_curly_possessive_family_relation_does_not_show_the_mentioned_owner(tmp_path, relation):
    root = project(tmp_path)
    manifest(root)
    cast, context = source_context(root)
    raw = storyboard("John", description=f"Melizza’s {relation} waits in the hall.")
    assert identity.normalize_and_validate(raw, cast, context) == raw
