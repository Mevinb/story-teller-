"""Combine & Polish version routes share pipeline.story_versions with the MCP server."""
from types import SimpleNamespace

from flask import Flask
import pytest

import config
from pipeline import story_versions
from web import routes_combine


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    project = tmp_path / "tale"
    project.mkdir()
    (project / "combined_original.md").write_text("original", encoding="utf-8")
    (project / "combined_polished.md").write_text("polished text", encoding="utf-8")
    (project / "story_analysis.md").write_text("analysis", encoding="utf-8")
    (project / "combined_polished_1700000000.md").write_text("older", encoding="utf-8")
    server = SimpleNamespace(_list_combine_versions=lambda name: story_versions.list_versions(str(tmp_path / name)))
    app = Flask(__name__)
    app.testing = True
    routes_combine.register(app, server)
    return app.test_client(), project


def test_version_routes_list_read_rename_download_and_delete(setup):
    client, project = setup
    listed = client.get("/api/project/tale/combine/versions").get_json()["versions"]
    assert {v["suffix"] for v in listed} == {"latest", "1700000000"}
    latest = client.get("/api/project/tale/combine/version/latest").get_json()
    assert latest["revised"] == "polished text" and latest["analysis"] == "analysis" and latest["original_chars"] == 8
    assert client.get("/api/project/tale/combine/version/missing").status_code == 404

    assert client.post("/api/project/tale/combine/rename", json={"suffix": "latest"}).status_code == 400
    assert client.post("/api/project/tale/combine/rename", json={"suffix": "../x", "new_name": "a"}).status_code == 400
    renamed = client.post("/api/project/tale/combine/rename", json={"suffix": "latest", "new_name": "Final cut!"})
    assert renamed.get_json() == {"status": "ok", "new_suffix": "Final_cut", "new_label": "Final cut!"}
    assert (project / "story_analysis_Final_cut.md").is_file()
    clash = client.post("/api/project/tale/combine/rename", json={"suffix": "1700000000", "new_name": "Final cut"})
    assert clash.status_code == 400

    download = client.get("/api/project/tale/combine/download/analysis?suffix=Final_cut")
    assert download.data == b"analysis" and "tale_story_analysis_Final_cut.md" in download.headers["Content-Disposition"]
    assert client.get("/api/project/tale/combine/download/polished?suffix=../../x").status_code == 400
    assert client.get("/api/project/tale/combine/download/bogus").status_code == 400

    assert client.post("/api/project/tale/combine/delete_version", json={}).status_code == 400
    assert client.post("/api/project/tale/combine/delete_version",
                       json={"suffix": "Final_cut"}).get_json() == {"status": "ok", "deleted": True}
    assert client.post("/api/project/tale/combine/delete").get_json() == {"status": "ok", "deleted": True}
    assert not list(project.glob("combined_*.md"))
