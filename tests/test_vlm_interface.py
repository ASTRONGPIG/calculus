import unittest

from src.problem_extraction.extractor import (
    build_extraction_prompt,
    is_extracted_complete,
    normalize_latex_noise,
    normalize_vlm_source,
)
from src.vlm.layer import parse_vlm_output


class VLMInterfaceTests(unittest.TestCase):
    def test_parse_vlm_json_output(self):
        parsed = parse_vlm_output(
            '{"latex": "\\\\int_0^1 e^x dx", "text": "compute the integral"}'
        )

        self.assertEqual(parsed["latex"], r"\int_0^1 e^x dx")
        self.assertEqual(parsed["text"], "compute the integral")

    def test_extraction_source_accepts_vlm_dict(self):
        source = normalize_vlm_source(
            {
                "image": "images/image1.png",
                "latex": r"\int_C xy\,ds",
                "text": "where C is the upper half of x^2+y^2=1",
                "raw_text": '{"latex": "...", "text": "..."}',
            }
        )

        self.assertEqual(source["latex"], r"\int_C xy\,ds")
        self.assertIn("upper half", source["text"])

    def test_extraction_completion_checks_structured_manifold_fields(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "problem": r"Evaluate \(\int_C xy\,ds\), where \(C\) is the upper half of the unit circle.",
            "integrand": "x*y",
            "variables": ["x", "y"],
            "normalized_measure": "arc_length",
            "dimension": 1,
            "domain": "upper half of the unit circle",
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }

        self.assertTrue(is_extracted_complete(extracted))

    def test_extraction_completion_blocks_missing_fields(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "problem": r"\int_C xy\,ds",
            "domain": "C",
            "complete": False,
            "missing_fields": ["domain"],
            "ambiguous_fields": [],
        }

        self.assertFalse(is_extracted_complete(extracted))

    def test_whole_curve_without_bounds_is_complete_test_data(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "problem": r"Evaluate \(\int_C x e^y\,ds\), where \(C: y=x^2\).",
            "integrand": "x*exp(y)",
            "variables": ["x", "y"],
            "raw_differential": "ds",
            "normalized_measure": "arc_length",
            "dimension": 1,
            "domain_symbol": "C",
            "domain": r"C is the whole curve y=x^2",
            "conditions": ["whole curve by default"],
            "complete": True,
            "missing_fields": [],
            "ambiguous_fields": [],
        }

        self.assertTrue(is_extracted_complete(extracted))

    def test_prompt_says_unbounded_manifold_defaults_to_whole_domain(self):
        source = normalize_vlm_source(
            {
                "image": "images/image34.png",
                "latex": r"\int_C x e^y\,ds,\quad y=x^2",
                "text": "",
                "raw_text": "",
            }
        )

        prompt = build_extraction_prompt(source)

        self.assertIn("whole curve/surface by default", prompt)
        self.assertIn("Do not mark bounds missing", prompt)
        self.assertIn(r"\int_C x e^y\,ds,\quad y=x^2", prompt)

    def test_problem_tex_overescaped_backslashes_are_collapsed(self):
        text = (
            r"Compute the surface integral \\(\\iint_S (x + y + z)\\,dS\\) "
            r"over \\(S\\)."
        )

        self.assertEqual(
            normalize_latex_noise(text),
            r"Compute the surface integral \(\iint_S (x + y + z)\,dS\) over \(S\).",
        )


if __name__ == "__main__":
    unittest.main()
