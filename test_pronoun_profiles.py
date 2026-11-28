"""Character profiles must never invent pronouns or write guesses into state."""
from pipeline.orchestrator import PipelineOrchestrator, resolve_explicit_pronouns


class FakeStateManager:
    def __init__(self, characters):
        self.characters = characters
        self.updates = []

    def load(self):
        return {"characters": self.characters, "metadata": {"premise": ""}}

    def get_character(self, name):
        return self.characters.get(name)

    def update_character(self, name, data):
        self.updates.append((name, data))


def _profiles(characters, present):
    pipeline = PipelineOrchestrator.__new__(PipelineOrchestrator)
    pipeline.state_manager = FakeStateManager(characters)
    text = pipeline._build_character_profiles({"characters_present": present}, chapter_num=1)
    return pipeline.state_manager, text


def test_unknown_gender_is_not_guessed_or_persisted():
    state, text = _profiles({"Nikita": {"description": "A veteran pilot."}}, ["Nikita"])
    assert state.updates == []
    assert "Pronouns: as established in prior prose" in text


def test_explicit_fields_are_respected():
    state, text = _profiles({
        "Ava": {"gender": "female"},
        "Rook": {"pronouns": "they/them"},
        "Unit-7": {"description": "Maintenance android (it/its)."},
    }, ["Ava", "Rook", "Unit-7"])
    assert "Ava (supporting) [Pronouns: she/her" in text
    assert "Rook (supporting) [Pronouns: they/them" in text
    assert "Unit-7 (supporting) [Pronouns: it/its" in text
    assert state.updates == []


def test_resolver_uses_only_unambiguous_cues():
    assert resolve_explicit_pronouns({"description": "He found her letter."}) == ""
    assert resolve_explicit_pronouns({"description": "She hunts the man who killed her father."}) == "she/her"
    assert resolve_explicit_pronouns({"description": "A synthetic repair automaton."}) == "it/its"
    assert resolve_explicit_pronouns({"gender": "Male"}) == "he/him"
    assert resolve_explicit_pronouns({"description": "Nikita, a pilot."}) == ""
