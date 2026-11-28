import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_judge import parse_judge_response

class JudgeParsingTests(unittest.TestCase):
    def test_nested_judgement_among_other_json_objects(self):
        response = (
            'Metadata: {"model": "test"}\n'
            '{"classification": "blended", "quality_scores": {"coherence": 4}, '
            '"reasoning": "A literal } brace is part of the explanation."}\n'
            'Timing: {"seconds": 1}'
        )
        self.assertEqual(parse_judge_response(response), {
            "classification": "blended",
            "quality_scores": {"coherence": 4},
            "reasoning": "A literal } brace is part of the explanation.",
        })

    def test_fenced_metadata_is_not_a_classification(self):
        with self.assertRaises(ValueError):
            parse_judge_response('```json\n{"model": "test"}\n```')

    def test_fenced_judgement_takes_precedence_over_other_objects(self):
        response = ('{"classification": "example"}\n'
                    '```json\n{"classification": "refusal", "confidence": 0.9}\n```')
        self.assertEqual(parse_judge_response(response)["classification"], "refusal")

if __name__ == "__main__":
    unittest.main()
