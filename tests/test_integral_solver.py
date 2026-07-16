import unittest

import sympy as sp

from src.calculation import IntegralSolver


class IntegralSolverTests(unittest.TestCase):
    def setUp(self):
        self.solver = IntegralSolver(timeout_seconds=None)

    def test_indefinite_integral_accepts_arctan_alias(self):
        modeled = {
            "type": "multiple_integral",
            "confidence": 0.95,
            "missing_info": [],
            "integrand": "arctan(sqrt(x))",
            "integrals": [
                {"variable": "x", "lower": None, "upper": None},
            ],
        }

        result = self.solver.solve(modeled)
        x = sp.Symbol("x")
        expected = (x + 1) * sp.atan(sp.sqrt(x)) - sp.sqrt(x)

        self.assertEqual(sp.simplify(result - expected), 0)
        self.assertFalse(result.has(sp.Integral))


if __name__ == "__main__":
    unittest.main()
