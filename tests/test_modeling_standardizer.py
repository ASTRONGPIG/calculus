import unittest

import sympy as sp

from src.modeling import model_problem


class ModelingStandardizerTests(unittest.TestCase):
    def test_models_indefinite_integral_without_bounds(self):
        result = model_problem(
            {
                "type": "indefinite_integral",
                "integrand": "x^3",
                "variables": ["x"],
                "confidence": 0.8,
            }
        )

        self.assertEqual(result["type"], "multiple_integral")
        self.assertEqual(result["strategy"], "direct")
        self.assertEqual(result["integrals"], [{"variable": "x", "lower": None, "upper": None}])

    def test_models_definite_integral_bounds(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "sin(x)",
                "variables": ["x"],
                "bounds": {"variable": "x", "lower": "0", "upper": "pi"},
            }
        )

        self.assertEqual(result["integrals"], [{"variable": "x", "lower": "0", "upper": "pi"}])

    def test_models_manifold_integral_with_gram_factor(self):
        result = model_problem(
            {
                "type": "manifold_integral_scalar",
                "integrand": "x",
                "confidence": 0.9,
            },
            {
                "requires_parameterization": True,
                "dimension": 1,
                "coordinate_count": 2,
                "confidence": 0.9,
                "parameterization": {
                    "parameters": ["t"],
                    "components": {"x": "t", "y": "t^2"},
                    "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
                },
            },
        )

        t = sp.Symbol("t")
        self.assertEqual(result["type"], "multiple_integral")
        self.assertEqual(result["strategy"], "gram_manifold")
        self.assertEqual(sp.simplify(sp.sympify(result["integrand"]) - t * sp.sqrt(4 * t**2 + 1)), 0)
        self.assertEqual(result["integrals"], [{"variable": "t", "lower": "0", "upper": "1"}])


if __name__ == "__main__":
    unittest.main()
