import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_judge import format_judge_prompt, load_rubrics


class RubricProvenanceTests(unittest.TestCase):
    def test_every_experiment_discloses_reconstruction_in_exported_prompt(self):
        rubrics = load_rubrics()
        self.assertEqual(rubrics["_provenance"]["status"], "reconstruction")
        for experiment in ("titration", "sycophancy", "wormholes"):
            with self.subTest(experiment=experiment):
                prompt = format_judge_prompt(experiment, "A task", "A response", rubrics)
                self.assertIn("RECONSTRUCTION:", prompt)
                self.assertIn("not the validated rubric used for historical results", prompt)


if __name__ == "__main__":
    unittest.main()
