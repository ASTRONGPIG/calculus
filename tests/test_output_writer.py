import unittest

import sympy as sp

from src.output.writer import PdfWriter


class OutputWriterTests(unittest.TestCase):
    def test_problem_is_tex_text_not_display_math(self):
        writer = PdfWriter()
        tex = writer.build_batch_tex(
            [
                {
                    "index": 1,
                    "success": True,
                    "extracted_latex": r"Compute \(\int_C e^y\,ds\), where \(C\) is a line segment.",
                    "result": sp.Integer(1),
                }
            ]
        )

        problem_start = tex.index(r"\noindent\textbf{Problem}")
        answer_start = tex.index(r"\noindent\textbf{Answer}")
        problem_block = tex[problem_start:answer_start]

        self.assertNotIn(r"\[", problem_block)
        self.assertIn(r"Compute \(\int_C e^y\,ds\)", problem_block)
        self.assertIn(r"\[", tex[answer_start:])


if __name__ == "__main__":
    unittest.main()
