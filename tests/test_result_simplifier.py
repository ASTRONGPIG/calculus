import unittest

import sympy as sp

from src.calculation.result_simplifier import simplify_result


class ResultSimplifierTests(unittest.TestCase):
    def test_keeps_inverse_trigonometric_result_real_and_short(self):
        x = sp.Symbol("x", positive=True)
        raw = sp.integrate(sp.atan(sp.sqrt(x)), x)

        result = simplify_result(raw)
        expected = (x + 1) * sp.atan(sp.sqrt(x)) - sp.sqrt(x)

        self.assertEqual(sp.simplify(result - expected), 0)
        self.assertTrue(result.has(sp.atan))
        self.assertFalse(result.has(sp.I))

    def test_rewrites_inverse_hyperbolic_functions_only(self):
        x = sp.Symbol("x", nonnegative=True)
        raw = sp.integrate(x * sp.sqrt(1 + 9 * x**4), (x, 0, 1))

        result = simplify_result(raw)

        self.assertFalse(result.has(sp.asinh))
        self.assertTrue(result.has(sp.log))
        self.assertEqual(sp.simplify(result - raw.rewrite(sp.log)), 0)

    def test_compacts_algebraic_result(self):
        x = sp.Symbol("x")

        result = simplify_result(x / (x + 1) + 1 / (x + 1))

        self.assertEqual(result, 1)

    def test_rejects_unevaluated_integral(self):
        x = sp.Symbol("x")

        with self.assertRaisesRegex(ValueError, "could not fully evaluate"):
            simplify_result(sp.Integral(sp.exp(x**x), x))


if __name__ == "__main__":
    unittest.main()
