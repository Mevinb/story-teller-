import json

from PIL import Image
import pytest

from pipeline.story_page_refs import _variant_age, page_age, resolve_reference
from pipeline import story_page_characters as characters


@pytest.mark.parametrize("name,text,expected", [
    ("John", "John and Sara, age 4, sit at the table.", None),
    ("Sara", "John and Sara, age 4, sit at the table.", "4"),
    ("John", "Four-year-old Sara and John sit at the table.", None),
    ("Sara", "Four-year-old Sara and John sit at the table.", "4"),
    ("John", "John watches little Sara with her book.", None),
    ("Sara", "John watches little Sara with her book.", "child"),
    ("John", "John's four-year-old daughter Sara holds a book.", None),
    ("Sara", "John's four-year-old daughter Sara holds a book.", "4"),
    ("John", "Sara, age 4, looks at John.", None),
    ("John", "John, age 30, sits beside Sara, age 4.", "30"),
    ("John", "John's age is 30.", "30"),
    ("Sara", "Sara is 4 years old.", "4"),
    ("Sara", "Sara, aged 18, reads a letter.", "18"),
    ("Sara", "College-aged Sara reads a letter.", "adult"),
    ("Sara", "Sara is an adult.", "adult"),
    ("Sara", "Young child Sara holds a book.", "young_child"),
    ("Sara", "Teenage Sara reads a book.", "teen"),
    ("Sara", "Infant Sara rests in her cot.", "infant"),
    ("John", "Sara's adult father John holds the book.", "adult"),
    ("Sara", "Adult John and Sara hold a book.", None),
    ("Asin's parents", "Four-year-old Asin's parents stand nearby.", None),
    ("Asin", "Four-year-old Asin's parents stand nearby.", "4"),
])
def test_scene_age_is_bound_to_the_named_person(name, text, expected):
    assert _variant_age(name, text) == expected


@pytest.mark.parametrize("name,description,expected", [
    ("John", "Father of Sara, aged 4.", "not specified"),
    ("Neria", "Mother of Tomas, aged 14.", "not specified"),
    ("Neria", "A woman with a 14-year-old son named Tomas.", "not specified"),
    ("John", "John and Neria's son, 14.", "not specified"),
    ("Tomas", "Elrico and Neria's son, 14.", "14"),
    ("Maya", "A 25-year-old archivist.", "25"),
    ("Maya", "An archivist, aged 25.", "25"),
    ("Maya", "Mid-forties business owner.", "Mid forties"),
])
def test_description_does_not_assign_a_childs_age_to_its_parent(name, description, expected):
    assert characters._age(name, description, {}, None)[0] == expected


def test_typed_stages_select_existing_buckets_without_claiming_exact_numeric_age(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"characters": {"Sara": {"description": "A college student."}}}))
    folder = tmp_path / "story_pages" / "characters"
    folder.mkdir(parents=True)
    for age in (4, 18):
        Image.new("RGB", (8, 12), "grey").save(folder / f"sara_{age}.png")
    adult_page = {"prompt": "College-aged Sara reads a book.", "references": [{"name": "Sara"}]}
    adult = characters.describe(str(tmp_path), "Sara", adult_page)
    assert adult["variant"] == "adult" and adult["origin"] == "provided"
    assert "adult; exact age not specified" in adult["description"] and "Scene age: 18" not in adult["description"]
    assert characters.image_path(str(tmp_path), adult["id"]).endswith("sara_18.png")
    assert resolve_reference(str(tmp_path), "Sara", {"prompt": "Little Sara holds a book."})[0].name == "sara_4.png"
    assert not (tmp_path / "story_pages" / "charecters" / "characters.json").exists()


def test_reviewed_stage_overrides_ambiguous_proximity_without_mutation(tmp_path):
    value = {"prompt": "John and Sara, age 4.", "character_stages": {"John": "adult", "Sara": "4"}}
    before = json.dumps(value, sort_keys=True)
    assert page_age(str(tmp_path), "John", value) == "adult"
    assert page_age(str(tmp_path), "Sara", value) == "4"
    assert json.dumps(value, sort_keys=True) == before
