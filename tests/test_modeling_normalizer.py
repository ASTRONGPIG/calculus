import unittest

from src.modeling.normalizer import (
    model_needs_repair,
    normalize_modeled_problem,
)


class ModelingNormalizerTests(unittest.TestCase):
    def test_accepts_missing_bounds_for_indefinite_integral(self):
        modeled = {
            "type": "multiple_integral",
            "confidence": 0.5,
            "missing_info": ["bounds"],
            "integrand": "x**3",
            "integrals": [{"variable": "x"}],
        }

        result = normalize_modeled_problem(modeled, "indefinite_integral")

        self.assertEqual(result["type"], "multiple_integral")
        self.assertEqual(result["missing_info"], [])
        self.assertEqual(
            result["integrals"],
            [{"variable": "x", "lower": None, "upper": None}],
        )
        self.assertFalse(model_needs_repair(result, "indefinite_integral"))

    def test_recovers_usable_unsupported_indefinite_model(self):
        modeled = {
            "type": "unsupported",
            "confidence": 0.4,
            "missing_info": ["Indefinite integral; no bounds specified"],
            "integrand": "exp(x**2)",
            "variable": "x",
        }

        result = normalize_modeled_problem(modeled, "indefinite_integral")

        self.assertEqual(result["type"], "multiple_integral")
        self.assertEqual(result["missing_info"], [])
        self.assertEqual(result["integrals"][0]["variable"], "x")

    def test_requires_repair_when_integrand_is_missing(self):
        modeled = {
            "type": "unsupported",
            "missing_info": ["bounds"],
        }

        result = normalize_modeled_problem(modeled, "indefinite_integral")

        self.assertTrue(model_needs_repair(result, "indefinite_integral"))

    def test_does_not_relax_definite_integral(self):
        modeled = {
            "type": "multiple_integral",
            "missing_info": ["bounds"],
            "integrand": "x",
            "integrals": [{"variable": "x"}],
        }

        result = normalize_modeled_problem(modeled, "definite_integral")

        self.assertEqual(result, modeled)


if __name__ == "__main__":
    unittest.main()
