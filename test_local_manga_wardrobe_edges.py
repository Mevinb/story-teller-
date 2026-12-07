"""Legacy outfit repair respects source gaps and individual-page stage boundaries."""
import copy
import hashlib

from pipeline import local_manga as local
from pipeline import story_page_identity
from test_local_manga import make_project, script


def saved_page(root, number, chapter, outfit, *, page_index=0, transition="new_scene"):
    page = copy.deepcopy(script()["pages"][0])
    page.update(number=number, chapter=chapter, scene=1, wardrobe={"Maya": outfit})
    page["panels"][0]["characters"][0]["outfit"] = outfit
    page["context"] = {"transition": transition, "location": "Study", "time": "Daytime",
                       "ending_context": {"wardrobe": {"Maya": outfit}, "locked_outfits": {"Maya": outfit}}}
    text = local._scenes(dict(local._chapters(root))[chapter])[0]
    cast = story_page_identity.read_cast(root, local._chapters(root))
    return {"number": number, "chapter": chapter, "scene": 1, "scene_page_index": page_index,
            "revision": 1, "script": page, "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "planner_signature": local._planner_signature(root, cast, local.settings(root))}


def test_legacy_repair_does_not_carry_costumes_across_stale_source_gap(tmp_path):
    root = make_project(tmp_path / "gap")
    canonical = (root / "state.json").read_bytes()
    first = saved_page(root, 1, 1, "Red coat and dark trousers")
    stale = saved_page(root, 2, 1, "Green coat and dark trousers", page_index=1)
    stale["source_sha256"] = "source-changed-after-this-page-was-made"
    current = saved_page(root, 3, 2, "ordinary college attire", transition="continuation")
    state = {"pages": [first, stale, current]}
    prior = copy.deepcopy(state["pages"][:2])
    local._repair_record_wardrobe(root, state, current)
    actor = current["script"]["panels"][0]["characters"][0]
    assert "crew-neck top" in actor["outfit"]
    assert "coat" not in actor["outfit"].lower()
    assert current["script"]["context"]["previous_page_number"] is None
    assert state["pages"][:2] == prior
    assert (root / "state.json").read_bytes() == canonical


def test_remaking_early_page_does_not_require_later_scene_wardrobe_stages(tmp_path, monkeypatch):
    root = make_project(tmp_path / "partial")
    current = saved_page(root, 1, 1, "ordinary college attire")
    current["script"]["panels"][0]["wardrobe_stage"] = 0
    later = saved_page(root, 2, 1, "Red jacket and jeans", page_index=1, transition="continuation")
    later["script"]["panels"][0]["wardrobe_stage"] = 1
    original_later = copy.deepcopy(later)
    stages = [{"Maya": "ordinary college attire"}, {"Maya": "Red jacket and jeans"}]
    monkeypatch.setattr(local, "_wardrobe_note", lambda *args: {"stages": copy.deepcopy(stages)})
    local._repair_record_wardrobe(root, {"pages": [current, later]}, current)
    assert current["revision"] == 2 and current["dirty"]
    assert current["script"]["panels"][0]["wardrobe_stage"] == 0
    assert "crew-neck top" in current["script"]["panels"][0]["characters"][0]["outfit"]
    assert later == original_later
    assert stages == [{"Maya": "ordinary college attire"}, {"Maya": "Red jacket and jeans"}]
