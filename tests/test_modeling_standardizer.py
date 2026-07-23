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

    def test_simplifies_square_root_using_nonnegative_bound(self):
        result = model_problem(
            {
                "type": "multiple_integral",
                "integrand": "sqrt(2)*r**2*sqrt(r**2)*cos(theta)**2",
                "integrals": [
                    {"variable": "r", "lower": "0", "upper": "cos(theta)"},
                    {"variable": "theta", "lower": "-pi/2", "upper": "pi/2"},
                ],
            }
        )

        self.assertEqual(result["integrand"], "sqrt(2)*r**3*cos(theta)**2")

    def test_simplifies_hyperbolic_double_angle_square_root(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "sqrt(cosh(2*t) + 1)/sqrt(cosh(2*t))",
                "integrals": [
                    {"variable": "t", "lower": "0", "upper": "log(2)"},
                ],
            }
        )

        self.assertEqual(
            result["integrand"],
            "sqrt(2)*cosh(t)/sqrt(cosh(2*t))",
        )

    def test_keeps_absolute_value_for_unknown_trigonometric_sign(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "sqrt(1 + cos(2*t))",
                "integrals": [
                    {"variable": "t", "lower": "-pi", "upper": "pi"},
                ],
            }
        )

        self.assertEqual(result["integrand"], "sqrt(2)*Abs(cos(t))")

    def test_extracts_parameter_square_before_double_angle_rewrite(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "sqrt(a**2*(1 + cos(t)))",
                "integrals": [
                    {"variable": "t", "lower": "-2*pi", "upper": "2*pi"},
                ],
            }
        )

        self.assertEqual(
            result["integrand"],
            "sqrt(2)*Abs(a)*Abs(cos(t/2))",
        )

    def test_rewrites_double_angle_factor_mixed_with_other_expression(self):
        result = model_problem(
            {
                "type": "multiple_integral",
                "integrand": "sqrt((x + 1)*(1 + cos(t)))",
                "integrals": [
                    {"variable": "x", "lower": "0", "upper": "1"},
                    {"variable": "t", "lower": "-2*pi", "upper": "2*pi"},
                ],
            }
        )

        self.assertEqual(
            result["integrand"],
            "sqrt(2)*sqrt(x + 1)*Abs(cos(t/2))",
        )

    def test_keeps_absolute_value_when_bounds_do_not_prove_sign(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "Abs(x)",
                "integrals": [
                    {"variable": "x", "lower": "-1", "upper": "1"},
                ],
            }
        )

        self.assertEqual(result["integrand"], "Abs(x)")

    def test_leaves_unrelated_integrand_unchanged(self):
        result = model_problem(
            {
                "type": "definite_integral",
                "integrand": "sin(x) + x**2",
                "integrals": [
                    {"variable": "x", "lower": "0", "upper": "pi"},
                ],
            }
        )

        self.assertEqual(result["integrand"], "sin(x) + x**2")


if __name__ == "__main__":
    unittest.main()
