import unittest

from src.common import load_json_from_llm


class JsonUtilsTests(unittest.TestCase):
    def test_load_json_escapes_latex_backslashes(self):
        data = load_json_from_llm(
            r'{"problem": "Evaluate \(\int_C e^y \, ds\), where \(C\) is a line segment."}'
        )

        self.assertEqual(
            data["problem"],
            r"Evaluate \(\int_C e^y \, ds\), where \(C\) is a line segment.",
        )

    def test_load_json_preserves_latex_commands_that_look_like_json_escapes(self):
        data = load_json_from_llm(
            r'{"problem": "where \(C\) goes from \((0,0)\) \rightarrow \((1,2)\)"}'
        )

        self.assertEqual(
            data["problem"],
            r"where \(C\) goes from \((0,0)\) \rightarrow \((1,2)\)",
        )


if __name__ == "__main__":
    unittest.main()
