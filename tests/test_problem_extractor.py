import unittest
from unittest.mock import Mock

from src.problem_extraction.extractor import ProblemExtractor
from src.problem_extraction.validation import validate_problem_tex


SOURCE = {
    "image": "image39.png",
    "latex": "x^3+y^3=3xy",
    "text": "find the enclosed area",
    "raw_text": "",
}


class ProblemExtractorTests(unittest.TestCase):
    def make_extractor(self, first, repairs=()):
        extractor = ProblemExtractor.__new__(ProblemExtractor)
        extractor.max_retries = 2
        extractor._ask_llm = Mock(return_value=first)
        extractor._repair_with_feedback = Mock(side_effect=list(repairs))
        return extractor

    def test_returns_structured_fields_and_normalizes_area_integrand(self):
        extractor = self.make_extractor(
            {
                "type": "manifold_integral_scalar",
                "problem": "Find the enclosed area.",
                "variables": ["x", "y"],
                "normalized_measure": "planar_area",
                "dimension": 2,
                "domain": "the enclosed region",
                "complete": True,
                "missing_fields": [],
                "ambiguous_fields": [],
            }
        )

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["integrand"], "1")
        self.assertEqual(result["variables"], ["x", "y"])
        self.assertEqual(result["domain"], "the enclosed region")
        self.assertEqual(result["attempt"], 1)
        extractor._repair_with_feedback.assert_not_called()

    def test_retries_until_local_validation_passes_then_stops(self):
        extractor = self.make_extractor(
            {
                "type": "definite_integral",
                "problem": "Compute the integral.",
                "integrand": "x",
                "variables": ["x"],
                "complete": True,
                "missing_fields": [],
                "ambiguous_fields": [],
            },
            repairs=[
                {
                    "type": "definite_integral",
                    "problem": "Compute the integral from 0 to 1.",
                    "integrand": "x",
                    "variables": ["x"],
                    "bounds": {"variable": "x", "lower": "0", "upper": "1"},
                    "complete": True,
                    "missing_fields": [],
                    "ambiguous_fields": [],
                }
            ],
        )

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(extractor._repair_with_feedback.call_count, 1)

    def test_invalid_bound_expression_retries_and_normalizes_bounds(self):
        invalid = {
            "type": "definite_integral",
            "problem": "Compute the integral.",
            "integrand": "x",
            "variables": ["x"],
            "bounds": [{"variable": "x", "lower": "0", "upper": "e^{x}"}],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }
        valid = {
            **invalid,
            "bounds": [{"variable": "x", "lower": 0, "upper": 1}],
        }
        extractor = self.make_extractor(invalid, repairs=[valid])

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(
            result["bounds"],
            [{"variable": "x", "lower": "0", "upper": "1"}],
        )
        self.assertIn("bounds[0].upper", result["attempts"][0]["missing_fields"])

    def test_invalid_integrand_retries_and_normalizes_expression(self):
        invalid = {
            "type": "indefinite_integral",
            "problem": "Compute the integral.",
            "integrand": "e^{x}",
            "variables": ["x"],
            "bounds": None,
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }
        valid = {**invalid, "integrand": "exp(x)"}
        extractor = self.make_extractor(invalid, repairs=[valid])

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(result["integrand"], "exp(x)")
        self.assertIn(
            "integrand.expression",
            result["attempts"][0]["missing_fields"],
        )

    def test_inverse_trigonometric_aliases_are_normalized(self):
        extractor = self.make_extractor(
            {
                "type": "indefinite_integral",
                "problem": r"Integrate \(\arctan(\sqrt{x})\) with respect to \(x\).",
                "integrand": "arctan(sqrt(x))",
                "variables": ["x"],
                "bounds": None,
                "complete": True,
                "missing_fields": [],
                "ambiguous_fields": [],
            }
        )

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["integrand"], "atan(sqrt(x))")
        self.assertNotIn("a**2", result["integrand"])
        extractor._repair_with_feedback.assert_not_called()

    def test_stops_after_three_failed_attempts(self):
        invalid = {
            "type": "definite_integral",
            "problem": "Compute the integral.",
            "integrand": "x",
            "variables": ["x"],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }
        extractor = self.make_extractor(invalid, repairs=[invalid, invalid])

        result = extractor.extract_result(SOURCE)

        self.assertFalse(result["complete"])
        self.assertEqual(result["attempt"], 3)
        self.assertEqual(len(result["attempts"]), 3)
        self.assertEqual(extractor._repair_with_feedback.call_count, 2)

    def test_invalid_json_error_is_retried(self):
        valid = {
            "type": "indefinite_integral",
            "problem": "Compute the integral.",
            "integrand": "x",
            "variables": ["x"],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }
        extractor = ProblemExtractor.__new__(ProblemExtractor)
        extractor.max_retries = 2
        extractor._ask_llm = Mock(side_effect=ValueError("invalid JSON"))
        extractor._repair_with_feedback = Mock(return_value=valid)

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["attempt"], 2)
        self.assertIn("valid_json", result["attempts"][0]["missing_fields"])

    def test_math_outside_math_mode_is_retried(self):
        invalid = {
            "type": "definite_integral",
            "problem": r"Evaluate \int_0^1 x^2\,dx.",
            "integrand": "x**2",
            "variables": ["x"],
            "bounds": [{"variable": "x", "lower": "0", "upper": "1"}],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }
        valid = {**invalid, "problem": r"Evaluate \(\int_0^1 x^2\,dx\)."}
        extractor = self.make_extractor(invalid, repairs=[valid])

        result = extractor.extract_result(SOURCE)

        self.assertTrue(result["complete"])
        self.assertEqual(result["attempt"], 2)
        self.assertIn(
            "problem.math_outside_math_mode",
            result["attempts"][0]["missing_fields"],
        )

    def test_problem_tex_validator_checks_invalid_fragments(self):
        self.assertEqual(validate_problem_tex(r"Evaluate \(x^2\)."), [])
        self.assertIn(
            "problem.unbalanced_math_delimiters",
            validate_problem_tex(r"Evaluate \(x^2."),
        )
        self.assertIn(
            "problem.forbidden_math_delimiter",
            validate_problem_tex(r"Evaluate $x^2$."),
        )
        self.assertIn(
            "problem.forbidden_tex_command",
            validate_problem_tex(r"Evaluate \input{secret}."),
        )


if __name__ == "__main__":
    unittest.main()
