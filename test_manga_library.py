"""Finished-page storage, insert labels and publication regression coverage."""
import io
import json

from flask import Flask
from PIL import Image
import pytest

import config
from pipeline import manga_library
from web import routes_manga_library


def picture(color="green", kind="PNG"):
    result = io.BytesIO()
    Image.new("RGB", (40, 60), color).save(result, format=kind)
    return result.getvalue()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def client(tmp_path, monkeypatch):
    directory = tmp_path / "demo"
    directory.mkdir()
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    app = Flask(__name__)
    routes_manga_library.register(app, None)
    with app.test_client() as browser:
        yield browser, directory


def post(browser, label, data=None):
    return browser.post("/api/project/demo/manga-pages", data={"label": label, "image": (io.BytesIO(data or picture()), "page.png")})


def labels(response):
    return [page["label"] for page in response.json["pages"]]


def test_empty_library_creates_dedicated_project_folder(client):
    browser, directory = client
    response = browser.get("/api/project/demo/manga-pages")
    assert response.status_code == 200
    assert response.json == {"folder": "projects/demo/manga_pages", "count": 0, "pages": []}
    assert (directory / "manga_pages").is_dir()


def test_uploaded_insertions_sort_and_download_without_renumbering(client):
    browser, directory = client
    for label in ("124", "123_b", "123_aa", "123_z", "123", "123_A", "12", "2"):
        assert post(browser, label).status_code == 201
    response = browser.get("/api/project/demo/manga-pages")
    assert labels(response) == ["2", "12", "123", "123_a", "123_b", "123_z", "123_aa", "124"]
    page = next(page for page in response.json["pages"] if page["label"] == "123_a")
    assert (page["width"], page["height"]) == (40, 60)
    assert (directory / "manga_pages" / "123_a.png").is_file()
    assert browser.get(page["url"]).data == picture()
    assert 'filename=123_a.png' in browser.get("/api/project/demo/manga-pages/123_a/image?download=1").headers["Content-Disposition"]


def test_duplicate_and_rename_conflicts_preserve_original_files(client):
    browser, directory = client
    assert post(browser, "123").status_code == 201
    assert post(browser, "123_a", picture("blue", "JPEG")).status_code == 201
    assert post(browser, "000123").status_code == 409
    assert browser.patch("/api/project/demo/manga-pages/123", json={"label": "123_a"}).status_code == 409
    response = browser.patch("/api/project/demo/manga-pages/123_a", json={"label": "123_b"})
    assert response.status_code == 200 and labels(response) == ["123", "123_b"]
    assert not (directory / "manga_pages" / "123_a.jpg").exists()
    assert (directory / "manga_pages" / "123_b.jpg").is_file()
    assert browser.patch("/api/project/demo/manga-pages/123_b", json={"label": "123_b"}).status_code == 200


@pytest.mark.parametrize("label", ["0", "-1", "123_", "123_a1", "../1", "/tmp/1", "1.png", "", "10000000000", "1_abcdefghi"])
def test_invalid_labels_do_not_create_images(client, label):
    browser, directory = client
    assert post(browser, label).status_code == 400
    assert not list(directory.rglob("*.png"))


def test_invalid_upload_missing_page_and_unknown_project_responses(client):
    browser, _ = client
    assert browser.post("/api/project/demo/manga-pages", data={"label": "1"}).status_code == 400
    assert post(browser, "1", b"not an image").status_code == 400
    assert post(browser, "1", picture(kind="GIF")).status_code == 400
    assert browser.get("/api/project/demo/manga-pages/1/image").status_code == 404
    assert browser.patch("/api/project/demo/manga-pages/1", json={"label": "2"}).status_code == 404
    assert browser.patch("/api/project/demo/manga-pages/1", json=[]).status_code == 400
    assert browser.get("/api/project/missing/manga-pages").status_code == 404


def test_drop_in_numeric_images_are_visible_without_index(client):
    browser, directory = client
    folder = directory / "manga_pages"
    folder.mkdir()
    (folder / "123_b.webp").write_bytes(picture(kind="WEBP"))
    (folder / "124.png").write_bytes(picture())
    (folder / "notes.png").write_bytes(picture())
    (folder / "123_a.png").write_text("incomplete image")
    response = browser.get("/api/project/demo/manga-pages")
    assert labels(response) == ["123_b", "124"]
    assert not (folder / ".library.json").exists()


def test_library_and_project_symlinks_are_not_followed(client, tmp_path):
    browser, directory = client
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "1.png").write_bytes(picture())
    (directory / "manga_pages").symlink_to(outside, target_is_directory=True)
    assert browser.get("/api/project/demo/manga-pages").status_code == 400
    assert browser.get("/api/project/demo/manga-pages/1/image").status_code == 400
    (directory / "manga_pages").unlink()
    (tmp_path / "alias").symlink_to(directory, target_is_directory=True)
    assert browser.get("/api/project/alias/manga-pages").status_code == 404
    folder = directory / "manga_pages"
    folder.mkdir()
    (folder / "1.png").symlink_to(outside / "1.png")
    assert labels(browser.get("/api/project/demo/manga-pages")) == []
    assert browser.get("/api/project/demo/manga-pages/1/image").status_code == 404
    assert post(browser, "1").status_code == 409
    (folder / ".library.json").symlink_to(outside / "secret.json")
    assert browser.get("/api/project/demo/manga-pages").status_code == 400


def generated(directory, source="Page prompts", number=123, color="green", token="a"):
    if source == "Page prompts":
        folder, field = directory / "story_pages" / "images", "renders"
        filename = f"renders/page_{number:04d}_{token * 64}_{token * 12}.png"
        record = {"number": number, "file": filename, "status": "ready"}
        state = {field: {str(number): record}}
    else:
        folder, field = directory / "local_manga", "pages"
        filename = f"renders/page_{number:04d}_{token * 16}_lettered.png"
        record = {"number": number, "file": filename, "status": "ready", "chapter": 2, "scene": 3}
        state = {field: [record]}
    path = folder / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(picture(color))
    save_json(folder / "run.json", state)
    return path, record


def test_generated_pages_publish_and_keep_renamed_label_on_future_versions(client):
    browser, directory = client
    original, _ = generated(directory)
    base = "/api/project/demo/manga-pages"
    response = browser.get(base)
    assert labels(response) == ["123"] and response.json["pages"][0]["source"] == "Page prompts"
    assert original.exists()
    assert browser.patch(base + "/123", json={"label": "123_a"}).status_code == 200
    newer, _ = generated(directory, color="blue", token="b")
    response = browser.get(base)
    assert labels(response) == ["123_a"]
    assert browser.get(base + "/123_a/image").data == newer.read_bytes()
    assert original.exists() and newer.exists()
    assert not (directory / "manga_pages" / "123.png").exists()
    assert labels(browser.get(base)) == ["123_a"]


def test_manual_pages_and_edits_survive_generated_collisions_and_updates(client):
    browser, directory = client
    assert post(browser, "123", picture("red")).status_code == 201
    generated(directory)
    generated(directory, source="Local manga")
    base = "/api/project/demo/manga-pages"
    response = browser.get(base)
    assert labels(response) == ["123", "123_a", "123_b"]
    assert browser.get(base + "/123/image").data == picture("red")
    (directory / "manga_pages" / "123_a.png").write_bytes(picture("purple"))
    generated(directory, color="blue", token="b")
    assert labels(browser.get(base)) == ["123", "123_a", "123_b"]
    assert browser.get(base + "/123_a/image").data == picture("purple")
    local = next(page for page in browser.get(base).json["pages"] if page["label"] == "123_b")
    assert local["source"] == "Local manga" and local["chapter"] == 2 and local["scene"] == 3


def test_failed_remake_keeps_prior_success_and_bad_source_paths_are_ignored(client):
    browser, directory = client
    source, record = generated(directory)
    record["status"] = "failed"
    records = {"123": record, "124": {"number": 124, "file": "../../secret.png", "status": "ready"}}
    save_json(directory / "story_pages" / "images" / "run.json", {"renders": records})
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["123"]
    assert source.exists()


def test_renaming_a_manual_replacement_keeps_it_protected_from_new_renders(client):
    browser, directory = client
    generated(directory)
    base = "/api/project/demo/manga-pages"
    assert labels(browser.get(base)) == ["123"]
    replacement = picture("purple")
    (directory / "manga_pages" / "123.png").write_bytes(replacement)
    assert browser.patch(base + "/123", json={"label": "123_a"}).status_code == 200
    generated(directory, color="blue", token="b")
    assert labels(browser.get(base)) == ["123_a"]
    assert browser.get(base + "/123_a/image").data == replacement


def test_classic_lettered_pages_import_in_chapter_order(client):
    browser, directory = client
    for chapter, count in ((1, 2), (2, 1)):
        text = f"# Chapter {chapter}\n\nA map appeared."
        path = directory / "chapters" / f"chapter_{chapter:03d}.md"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        digest = __import__("hashlib").sha256(text.encode()).hexdigest()
        records = {}
        for page in range(1, count + 1):
            file = f"{digest}_p{page:02d}_lettered.png"
            render = directory / "manga" / "renders" / file
            render.parent.mkdir(parents=True, exist_ok=True)
            render.write_bytes(picture())
            records[str(page)] = {"page": page, "file": file}
        save_json(render.parent / (digest + ".lettered.json"), records)
    response = browser.get("/api/project/demo/manga-pages")
    assert labels(response) == ["1", "2", "3"]
    assert [page["chapter"] for page in response.json["pages"]] == [1, 1, 2]


def test_publication_failure_does_not_invalidate_finished_render(client, monkeypatch, caplog):
    _, directory = client
    monkeypatch.setattr(manga_library, "sync_generated", lambda project: (_ for _ in ()).throw(manga_library.StorageError("blocked")))
    manga_library.publish_generated(directory)
    assert "opening Manga pages will retry" in caplog.text


def test_malformed_source_rows_and_index_entries_do_not_hide_other_pages(client):
    browser, directory = client
    _, record = generated(directory, number=124)
    record["number"] = 124
    folder = directory / "story_pages" / "images"
    (folder / "renders" / "unsafe.png").symlink_to(directory / "missing.png")
    save_json(folder / "run.json", {"renders": {"bad": [], "123": {"number": 123, "file": "renders/unsafe.png"},
                                               "huge": {"number": 10**15, "file": record["file"]}, "124": record}})
    library = directory / "manga_pages"
    library.mkdir()
    save_json(library / ".library.json", {"sources": {"Page prompts:124": ["invalid"], "bad": {"label": []}}})
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["124"]


def test_failed_index_write_rolls_back_rename(client, monkeypatch):
    browser, directory = client
    generated(directory)
    base = "/api/project/demo/manga-pages"
    assert labels(browser.get(base)) == ["123"]
    index = (directory / "manga_pages" / ".library.json").read_bytes()
    monkeypatch.setattr(manga_library, "_save_index", lambda *args: (_ for _ in ()).throw(OSError("disk is full")))
    response = browser.patch(base + "/123", json={"label": "123_a"})
    assert response.status_code == 400
    assert (directory / "manga_pages" / "123.png").is_file()
    assert not (directory / "manga_pages" / "123_a.png").exists()
    assert (directory / "manga_pages" / ".library.json").read_bytes() == index
    assert labels(browser.get(base)) == ["123"]


def test_pending_generated_label_blocks_upload_rename_and_automatic_import(client):
    browser, directory = client
    assert post(browser, "123").status_code == 201
    manga_library.reserve_label(directory, "123_a", "job-one")
    try:
        assert post(browser, "123_a").status_code == 409
        assert browser.patch("/api/project/demo/manga-pages/123", json={"label": "123_a"}).status_code == 409
        generated(directory)
        assert labels(browser.get("/api/project/demo/manga-pages")) == ["123", "123_b"]
        with pytest.raises(manga_library.PageConflictError):
            manga_library.save_generated(directory, "123_a", picture(), {}, token="wrong-job")
        result = manga_library.save_generated(directory, "123_a", picture("blue"),
                                             {"prompt": "Mira opens the map", "after": "123", "chapter": 2}, token="job-one")
        assert [row["label"] for row in result["pages"]] == ["123", "123_a", "123_b"]
        inserted = next(row for row in result["pages"] if row["label"] == "123_a")
        assert inserted["source"] == "Image Harness" and inserted["chapter"] == 2
        saved = json.loads((directory / "manga_pages" / ".library.json").read_text())
        assert saved["sources"]["Image Harness:job-one"]["after"] == "123"
    finally:
        manga_library.release_label(directory, "123_a", "job-one")
    assert post(browser, "123_c").status_code == 201


def test_generated_publication_preserves_dropped_in_page_and_releases_reservation(client):
    _, directory = client
    manga_library.reserve_label(directory, "123_a", "job")
    path = directory / "manga_pages" / "000123_A.webp"
    path.write_bytes(picture("red", "WEBP"))
    try:
        with pytest.raises(manga_library.PageConflictError):
            manga_library.save_generated(directory, "123_a", picture("blue"), {}, token="job")
        assert path.read_bytes() == picture("red", "WEBP")
    finally:
        manga_library.release_label(directory, "123_a", "job")
    path.unlink()
    manga_library.upload(directory, "123_a", picture())


def test_generated_metadata_failure_removes_unpublished_image(client, monkeypatch):
    _, directory = client
    monkeypatch.setattr(manga_library, "_save_index", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        manga_library.save_generated(directory, "123_a", picture(), {"prompt": "A map"})
    assert not (directory / "manga_pages" / "123_a.png").exists()


def test_explicit_insert_position_survives_suffix_collisions_and_renaming(client):
    browser, directory = client
    for label in ("2", "2_a", "3", "100"):
        manga_library.upload(directory, label, picture())
    result = manga_library.upload(directory, "999", picture("blue"), after="2", before="2_a")
    assert [row["label"] for row in result["pages"]] == ["2", "999", "2_a", "3", "100"]
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "999", "2_a", "3", "100"]
    assert browser.patch("/api/project/demo/manga-pages/999", json={"label": "1"}).status_code == 200
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "1", "2_a", "3", "100"]
    # A new drop-in source retains its natural relation to the original pages.
    (directory / "manga_pages" / "4.png").write_bytes(picture("yellow"))
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "1", "2_a", "3", "4", "100"]


def test_generated_page_is_published_in_exact_gap_with_custom_label(client):
    browser, directory = client
    for label in ("2", "2_a", "3", "100"):
        manga_library.upload(directory, label, picture())
    manga_library.save_generated(directory, "2_b", picture("blue"), {"after": "2", "before": "2_a", "direction": "The middle scene."})
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "2_b", "2_a", "3", "100"]
    manga_library.save_generated(directory, "2_c", picture("green"), {"after": "2_b", "before": "2_a"})
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "2_b", "2_c", "2_a", "3", "100"]


def test_stale_upload_and_generated_gaps_preserve_all_existing_pages(client):
    browser, directory = client
    for label in ("2", "3", "100"):
        manga_library.upload(directory, label, picture())
    with pytest.raises(manga_library.PageConflictError, match="insertion point changed"):
        manga_library.upload(directory, "2_a", picture(), after="2", before="100")
    with pytest.raises(manga_library.PageConflictError, match="insertion point changed"):
        manga_library.save_generated(directory, "2_b", picture(), {"after": "2", "before": None})
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "3", "100"]
    assert not (directory / "manga_pages" / ".library.json").exists()


def test_positioned_upload_route_and_metadata_rollback(client, monkeypatch):
    browser, directory = client
    for label in ("2", "2_a", "100"):
        manga_library.upload(directory, label, picture())
    response = browser.post("/api/project/demo/manga-pages", data={"label": "999", "after": "2", "before": "2_a",
                           "image": (io.BytesIO(picture("blue")), "page.png")})
    assert response.status_code == 201
    assert labels(response) == ["2", "999", "2_a", "100"]
    original_index = (directory / "manga_pages" / ".library.json").read_bytes()
    monkeypatch.setattr(manga_library, "_save_index", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        manga_library.upload(directory, "2_b", picture(), after="2", before="999")
    assert not (directory / "manga_pages" / "2_b.png").exists()
    assert (directory / "manga_pages" / ".library.json").read_bytes() == original_index


@pytest.mark.parametrize("legacy_order", [False, True])
def test_later_imports_do_not_follow_a_middle_pages_custom_number(client, legacy_order):
    browser, directory = client
    for label in ("2", "2_a", "3"):
        manga_library.upload(directory, label, picture())
    manga_library.upload(directory, "999", picture("blue"), after="2", before="2_a")
    if legacy_order:
        path = directory / "manga_pages" / ".library.json"
        index = json.loads(path.read_text())
        index.pop("positioned_labels")
        path.write_text(json.dumps(index))
    # Both generated imports and files dropped into the folder belong later.
    generated(directory, number=4)
    (directory / "manga_pages" / "100.png").write_bytes(picture("purple"))
    assert labels(browser.get("/api/project/demo/manga-pages")) == ["2", "999", "2_a", "3", "4", "100"]
