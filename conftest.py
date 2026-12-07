"""Keep test-generated activity separate from the user's persistent system history."""
import os
from pathlib import Path
import tempfile


def pytest_configure(config):
    config._activity_scratch = tempfile.TemporaryDirectory(prefix="story-activity-tests-")
    config._activity_previous = os.environ.get("STORY_ACTIVITY_DB")
    os.environ["STORY_ACTIVITY_DB"] = str(Path(config._activity_scratch.name) / "activity.sqlite3")


def pytest_unconfigure(config):
    if not hasattr(config, "_activity_scratch"):
        return
    if config._activity_previous is None:
        os.environ.pop("STORY_ACTIVITY_DB", None)
    else:
        os.environ["STORY_ACTIVITY_DB"] = config._activity_previous
    config._activity_scratch.cleanup()
