"""Unit tests for systemic error detection and prevention safeguards."""
import shutil
import unittest
from unittest.mock import MagicMock

from agents.consistency import ConsistencyEngine
from agents.writer import SceneWriter
from agents.planner import _deduplicate_consecutive_scenes
from pipeline.orchestrator import PipelineOrchestrator


class SystemSafeguardsTestCase(unittest.TestCase):
    def setUp(self):
        self.mock_model = MagicMock()

    def test_unannounced_speaking_character_rejection(self):
        engine = ConsistencyEngine(self.mock_model)
        scene_plan = {
            "characters_present": ["Lyra", "Gideon"],
            "key_events": ["Search the workshop for the keystone prism."],
        }
        
        # Text with an unannounced NPC taking over speech
        hallucinated_text = (
            "Lyra searched through the brass shelves with Gideon standing guard. "
            "\"I found the prism,\" Eolande said, stepping from behind the furnace."
        )
        issues = engine.fast_validate(hallucinated_text, scene_plan)
        char_issues = [i for i in issues if i.get("type") == "character_contradiction"]
        self.assertTrue(any("Eolande" in i.get("detail", "") for i in char_issues))
        self.assertTrue(any(i.get("blocking") is True for i in char_issues))

        # Valid text with only approved cast speaking
        valid_text = (
            "Lyra searched through the brass shelves with Gideon standing guard. "
            "\"I found the prism,\" Lyra said, holding the glass aloft."
        )
        clean_issues = engine.fast_validate(valid_text, scene_plan)
        speaker_issues = [
            i for i in clean_issues
            if i.get("type") == "character_contradiction" and "speaking" in i.get("detail", "")
        ]
        self.assertEqual(len(speaker_issues), 0)

    def test_meta_narrative_leak_detection(self):
        engine = ConsistencyEngine(self.mock_model)
        scene_plan = {
            "characters_present": ["Vance"],
            "key_events": ["Navigate the derelict corridor."],
        }
        leaked_text = (
            "Vance walked down the corridor. "
            "The chapter number, prominently displayed as Chapter 2, was a clear indication of the ongoing narrative's progression."
        )
        issues = engine.fast_validate(leaked_text, scene_plan)
        meta_issues = [i for i in issues if "meta-narrative" in i.get("detail", "").lower()]
        self.assertTrue(len(meta_issues) > 0)
        self.assertTrue(meta_issues[0].get("blocking") is True)

    def test_writer_sanitizer_cleans_meta_prose(self):
        raw_text = (
            "Chapter 2 began in the maintenance tunnels under heavy fire.\n\n"
            "The chapter number, prominently displayed as \"Chapter 2,\" was a clear indication of the ongoing narrative's progression.\n\n"
            "Vance gripped the plasma cutter and cut through the blast hatch."
        )
        cleaned = SceneWriter._sanitize_scene_text(raw_text)
        self.assertNotIn("Chapter 2 began in", cleaned)
        self.assertIn("The scene opens in", cleaned)
        self.assertNotIn("The chapter number", cleaned)
        self.assertNotIn("ongoing narrative's progression", cleaned)
        self.assertIn("Vance gripped the plasma cutter", cleaned)

    def test_pronoun_extraction_and_injection(self):
        project_name = "test_pronoun_safeguards_proj"
        orch = PipelineOrchestrator(project_name=project_name, initialize_models=False)
        try:
            state_mgr = orch.state_manager
            state_mgr.initialize(
                title="Test Pronouns",
                genre="sci-fi",
                premise="Test",
                characters={
                    "Commander Vance": {
                        "description": "A seasoned female starship commander who led her crew through the war.",
                        "role": "protagonist",
                    },
                    "Nyx": {
                        "description": "An evasive rogue hacker who keeps his past shrouded in mystery.",
                        "role": "ally",
                    },
                    "Unit 7": {
                        "description": "A synthetic repair automaton designed for high-radiation EVA maintenance.",
                        "role": "supporting",
                    },
                },
            )

            scene = {"characters_present": ["Commander Vance", "Nyx", "Unit 7"]}
            profiles = orch._build_character_profiles(scene, chapter_num=1)
            
            self.assertIn("[Pronouns: she/her", profiles)
            self.assertIn("[Pronouns: he/him", profiles)
            self.assertIn("[Pronouns: it/its", profiles)

            # Building a prompt must never write inferred facts into state.
            loaded_chars = state_mgr.get_characters()
            for name in ("Commander Vance", "Nyx", "Unit 7"):
                self.assertFalse(loaded_chars[name].get("pronouns"), name)
        finally:
            shutil.rmtree(orch.project_dir, ignore_errors=True)

    def test_consecutive_scene_deduplication(self):
        scenes = [
            {
                "scene_number": 1,
                "summary": "Vance and Nyx stabilize the auxiliary quantum power grid.",
                "key_events": ["Reroute power coupling", "Stabilize the quantum reactor relay"],
            },
            {
                "scene_number": 2,
                "summary": "Vance works to stabilize the quantum power grid in the tunnels.",
                "key_events": ["Access relay terminal", "Stabilize the quantum reactor relay"],
            },
        ]
        _deduplicate_consecutive_scenes(scenes)
        self.assertIn("Advancing forward", scenes[1]["summary"])
        self.assertIn("Following the resolution of prior events", scenes[1]["key_events"][1])

    def test_honorific_canonical_key_and_state_persistence(self):
        from memory.state_manager import _canonical_character_key, _create_default_character
        # Check honorific stripping
        self.assertEqual(
            _canonical_character_key("Lady Seraphina Valerius"),
            _canonical_character_key("Seraphina Valerius"),
        )
        self.assertEqual(
            _canonical_character_key("Inquisitor Malakor"),
            _canonical_character_key("Malakor"),
        )
        self.assertEqual(
            _canonical_character_key("Commander Vance"),
            _canonical_character_key("Vance"),
        )

        # Check gender and pronoun preservation in _create_default_character
        char_dict = _create_default_character({
            "description": "A battle-hardened hunter",
            "gender": "male",
            "pronouns": "he/him",
        })
        self.assertEqual(char_dict["gender"], "male")
        self.assertEqual(char_dict["pronouns"], "he/him")

    def test_premature_character_pruning(self):
        from agents.planner import _prune_premature_characters
        scenes = [
            {
                "scene_number": 1,
                "summary": "Seraphina explores the ruined foyer of the manor alone.",
                "characters_present": ["Seraphina Valerius", "Inquisitor Malakor"],
                "key_events": ["Examine the shattered family seal"],
            },
            {
                "scene_number": 2,
                "summary": "Seraphina meets Inquisitor Malakor at the entrance and negotiates a truce.",
                "characters_present": ["Seraphina Valerius", "Inquisitor Malakor"],
                "key_events": ["Seraphina meets Malakor at the entrance to form a truce"],
            },
        ]
        _prune_premature_characters(scenes, ["Seraphina Valerius", "Inquisitor Malakor"])
        # Malakor should be pruned from Scene 1 because Scene 2 is where they first meet!
        self.assertEqual(scenes[0]["characters_present"], ["Seraphina Valerius"])
        # Malakor remains in Scene 2
        self.assertIn("Inquisitor Malakor", scenes[1]["characters_present"])


if __name__ == "__main__":
    unittest.main()
