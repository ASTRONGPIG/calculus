import unittest

from src.parameterization.parameterizer import (
    _missing_parameterization_fields,
    build_parameterization_prompt,
)


class ParameterizationPromptTests(unittest.TestCase):
    def test_prompt_defaults_whole_graph_curve_to_unbounded_parameter(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "problem": r"\int_C x e^y\,ds,\quad C: y=x^2",
            "dimension": 1,
            "domain": r"C is the whole curve y=x^2",
        }

        prompt = build_parameterization_prompt(extracted)

        self.assertIn("whole graph curve", prompt)
        self.assertIn("-inf<=t<=inf", prompt)
        self.assertIn('Use "-inf" and "inf"', prompt)

    def test_unbounded_parameter_bounds_are_valid(self):
        result = {
            "type": "line_integral_scalar",
            "parameterization": {
                "kind": "curve",
                "parameters": ["t"],
                "components": {"x": "t", "y": "t**2"},
                "bounds": [{"variable": "t", "lower": "-inf", "upper": "inf"}],
            },
            "missing_fields": [],
        }

        self.assertEqual(_missing_parameterization_fields(result), [])


if __name__ == "__main__":
    unittest.main()
