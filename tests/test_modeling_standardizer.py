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

    def test_orders_dependent_radial_bound_before_angular_bound(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "integrand": "1",
        }
        parameterized = {
            "requires_parameterization": True,
            "dimension": 2,
            "coordinate_count": 2,
            "parameterization": {
                "parameters": ["r", "theta"],
                "components": {"x": "r*cos(theta)", "y": "r*sin(theta)"},
                "bounds": [
                    {"variable": "theta", "lower": "0", "upper": "pi/2"},
                    {"variable": "r", "lower": "0", "upper": "3*sin(theta)"},
                ],
            },
        }

        result = model_problem(extracted, parameterized)

        self.assertEqual(
            [item["variable"] for item in result["integrals"]],
            ["r", "theta"],
        )

    def test_models_manifold_integral_with_gram_factor(self):
        result = model_problem(
            {
                "type": "manifold_integral_scalar",
                "integrand": "x",
            },
            {
                "requires_parameterization": True,
                "dimension": 1,
                "coordinate_count": 2,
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
