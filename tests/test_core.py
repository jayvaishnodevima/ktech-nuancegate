import json
from pathlib import Path
import tempfile
import unittest

from nuancegate import Router, load_config
from nuancegate.core import ConfigError


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nuancegate.json"


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.router = Router(load_config(SAMPLE))

    def test_routes_draft_and_send(self):
        self.assertEqual(self.router.route("Draft a project update")["intent"], "draft")
        self.assertEqual(self.router.route("Send a project update")["intent"], "send")

    def test_negation_is_blocked_and_unrelated_text_goes_to_review(self):
        self.assertEqual(self.router.route("Do not send a project update")["status"], "blocked")
        self.assertEqual(self.router.route("I don't want you to send a project update")["status"], "blocked")
        self.assertEqual(self.router.route("Draft a project update and send it")["reason"], "multiple_action_cues")
        self.assertEqual(self.router.route("Calculate eigenvalues")["status"], "review")

    def test_audit_excludes_exact_example(self):
        result = self.router.audit()
        self.assertEqual(len(result["examples"]), 14)
        self.assertEqual(len(result["contrasts"]), 5)
        self.assertTrue(all(item["pass"] for item in result["contrasts"]))

    def test_malformed_config_and_duplicate_example_rejected(self):
        config = load_config(SAMPLE)
        config["intents"][1]["examples"].append(config["intents"][0]["examples"][0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_required_slot_causes_review_when_missing(self):
        config = load_config(SAMPLE)
        config["intents"][1]["slots"] = {"recipient": "to (?P<value>the team)"}
        router = Router(config)
        result = router.route("Send a project update")
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "missing_slot:recipient")


if __name__ == "__main__":
    unittest.main()
