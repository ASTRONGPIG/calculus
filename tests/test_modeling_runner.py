import io
import unittest
from contextlib import redirect_stdout

from src.modeling.runner import run_modeling_only


class FakeVLMResult:
    def to_problem_dict(self):
        return {
            "image": "image1.png",
            "latex": r"\int_0^1 x\,dx",
            "text": "",
            "raw_text": "",
            "warnings": [],
        }


class FakeVLM:
    def read_image(self, _image_path):
        return FakeVLMResult()


class FakeExtractor:
    def extract_result(self, _vlm_result):
        return {
            "type": "definite_integral",
            "problem": r"Evaluate \(\int_0^1 x\,dx\).",
            "partial_problem": r"Evaluate \(\int_0^1 x\,dx\).",
            "integrand": "x",
            "variables": ["x"],
            "bounds": [{"variable": "x", "lower": "0", "upper": "1"}],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
            "attempt": 1,
            "attempts": [],
        }


class FakeParameterizer:
    def parameterize(self, extracted):
        return {
            "requires_parameterization": False,
            "type": extracted["type"],
            "problem": extracted["problem"],
            "parameterization": None,
            "missing_fields": [],
        }


class ModelingRunnerTests(unittest.TestCase):
    def test_model_only_stops_after_structured_modeling(self):
        output = io.StringIO()
        with redirect_stdout(output):
            results = run_modeling_only(
                ["image1.png"],
                vlm_layer=FakeVLM(),
                extractor=FakeExtractor(),
                parameterizer=FakeParameterizer(),
            )

        self.assertTrue(results[0]["complete"])
        self.assertEqual(results[0]["modeled"]["type"], "multiple_integral")
        self.assertIn("[4] Modeling:", output.getvalue())
        self.assertNotIn("SymPy calculation", output.getvalue())


if __name__ == "__main__":
    unittest.main()
