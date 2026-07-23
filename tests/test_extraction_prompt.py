import unittest

from src.problem_extraction.extractor import build_extraction_prompt


class ExtractionPromptTests(unittest.TestCase):
    def test_prompt_keeps_required_protocol(self):
        prompt = build_extraction_prompt(
            {
                "image": "image1.png",
                "latex": r"\int_C x\,ds",
                "text": r"C: y=x^2",
                "raw_text": "",
            }
        )

        self.assertIn("Return ONLY valid JSON", prompt)
        self.assertIn("manifold_integral_scalar", prompt)
        self.assertIn("area, arc length, or volume", prompt)
        self.assertIn("whole curve/surface", prompt)
        self.assertIn("missing_fields", prompt)
        self.assertIn("Python/SymPy syntax in integrand and bounds", prompt)
        self.assertNotIn("confidence", prompt.lower())
        self.assertIn("Never use TeX forms", prompt)
        self.assertIn("inner integral to the outer integral", prompt)
        self.assertIn(r"Valid: Evaluate \(\int_0^1 x^2\,dx\)", prompt)
        self.assertIn(r"Invalid: Evaluate \int_0^1 x^2\,dx", prompt)
        self.assertIn('"variable": "x", "lower": "0", "upper": "1"', prompt)
        self.assertIn(r"\int_C x\,ds", prompt)


if __name__ == "__main__":
    unittest.main()
