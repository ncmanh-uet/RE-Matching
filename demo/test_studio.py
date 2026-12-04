"""Regression tests for the workbench's replay and live routing."""
import unittest
from unittest.mock import Mock, patch

from core import load_study
from studio import run_studio


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = load_study()

    def card(self, index, text=None):
        source = self.study["cases"][index]
        return dict(id=f"E{index}", sentence=text or " ".join(source["sentence"]),
                    head=source["head"], tail=source["tail"])

    def test_replay_resolves_original_and_never_loads_model(self):
        loader = Mock()
        result = run_studio(dict(domain="nyt", cards=[self.card(0), self.card(2)]), self.study, loader)
        self.assertEqual(result["E0"], dict(base=self.study["cases"][0]["id"], mode="replay"))
        self.assertEqual(result["E2"]["mode"], "replay")
        loader.assert_not_called()

    def test_mixed_batch_routes_only_changed_inputs_to_checkpoint(self):
        loader = Mock()
        loader.return_value.trace_many.return_value = [dict(trace={}, scores={})] * 2
        edited = self.card(0, " ".join(self.study["cases"][0]["sentence"]) + " today")
        another = dict(edited, id="added", sentence=edited["sentence"] + " .")
        with patch("studio.checkpoint_available", return_value=True):
            result = run_studio(dict(domain="nyt", cards=[self.card(2), edited, another]), self.study, loader)
        rows, labels = loader.return_value.trace_many.call_args.args
        self.assertEqual(len(rows), 2)
        self.assertEqual(labels, self.study["domains"]["nyt"])
        self.assertEqual(result["E2"]["mode"], "replay")
        self.assertEqual(result["added"]["case"]["mode"], "live")
        self.assertIsNone(result["E0"]["case"]["gold"])

    def test_missing_weights_report_error_for_changed_input(self):
        loader = Mock()
        altered = self.card(0, " ".join(self.study["cases"][0]["sentence"]) + " today")
        with patch("studio.checkpoint_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "trọng số BERT"):
                run_studio(dict(domain="nyt", cards=[altered]), self.study, loader)
        loader.assert_not_called()

    def test_invalid_span_blocks_whole_batch(self):
        loader = Mock()
        invalid = dict(self.card(2), tail=[-1, 0])
        with self.assertRaisesRegex(ValueError, "span TAIL"):
            run_studio(dict(domain="nyt", cards=[self.card(0), invalid]), self.study, loader)
        loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
