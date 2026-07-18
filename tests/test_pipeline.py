import io
import unittest
from contextlib import redirect_stdout

from src.pipeline import IntegralPipeline


class FakeVLMResult:
    def to_problem_dict(self):
        return {
            "image": "image1.png",
            "latex": r"\int_C 1\,ds",
            "text": "",
            "warnings": [],
        }


class FakeVLM:
    def read_image(self, _image_path):
        return FakeVLMResult()


class FakeExtractor:
    def extract_result(self, _vlm_result):
        return {
            "type": "manifold_integral_scalar",
            "problem": r"Evaluate \(\int_C 1\,ds\).",
            "partial_problem": "",
            "integrand": "1",
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }


class IncompleteParameterizer:
    def parameterize(self, _extracted):
        return {
            "requires_parameterization": True,
            "method": "unsupported",
            "tool": None,
            "dimension": 1,
            "coordinate_count": None,
            "modeling_problem": "",
            "parameterization": None,
            "missing_fields": ["valid_parameterization"],
            "error_type": "ValueError",
            "error": "invalid parameterization JSON",
        }


class UnusedSolver:
    def solve(self, _problem):
        raise AssertionError("solver must not run after incomplete parameterization")


class PipelineTests(unittest.TestCase):
    def test_incomplete_parameterization_returns_failure_without_raising(self):
        pipeline = IntegralPipeline(
            vlm_layer=FakeVLM(),
            extractor=FakeExtractor(),
            parameterizer=IncompleteParameterizer(),
            solver=UnusedSolver(),
        )

        output = io.StringIO()
        with redirect_stdout(output):
            results = pipeline.calculate_batch(
                ["image1.png"],
                indices=[1],
                write_output=False,
            )

        self.assertFalse(results[0]["success"])
        self.assertEqual(results[0]["error"], "invalid parameterization JSON")
        self.assertIn("Error result: ValueError", output.getvalue())
        self.assertNotIn("[4] Modeling", output.getvalue())


if __name__ == "__main__":
    unittest.main()
