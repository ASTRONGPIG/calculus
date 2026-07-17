import unittest

from src.parameterization.parameterizer import (
    ParameterizationLayer,
    _coordinate_count,
    _is_usable_tool_call,
    _manifold_dimension_from_parameters,
    _missing_parameterization_detail_fields,
    _missing_parameterization_fields,
    _normalize_parameterization,
    _parameterization_method,
    _parameterization_dimension,
    build_parameterization_prompt,
)
from src.parameterization.formatting import format_parameterization_report
from src.parameterization.tools import apply_layer_parameterization_tool, build_modeling_problem


class FakeParameterizationLayer(ParameterizationLayer):
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.max_retries = 2

    def _ask_llm(self, extracted, previous=None):
        self.calls += 1
        return self.outputs.pop(0)


def sample_extracted_problem():
    return {
        "type": "manifold_integral_scalar",
        "problem": r"Evaluate \(\int_C x\,ds\), where \(C\) is parameterized.",
        "dimension": 1,
        "domain": "C",
    }


class ParameterizationPromptTests(unittest.TestCase):
    def test_parameterization_retries_only_until_success(self):
        layer = FakeParameterizationLayer(
            [
                {"method": "unsupported", "missing_fields": ["parameterization"]},
                {
                    "method": "explicit",
                    "dimension": 1,
                    "coordinate_count": 2,
                    "parameterization": {
                        "parameters": ["t"],
                        "components": {"x": "t", "y": "t**2"},
                        "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
                    },
                    "missing_fields": [],
                },
            ]
        )

        result = layer.parameterize(sample_extracted_problem())

        self.assertEqual(layer.calls, 2)
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(len(result["attempts"]), 2)

    def test_parameterization_uses_at_most_three_total_attempts(self):
        layer = FakeParameterizationLayer(
            [{"method": "unsupported", "missing_fields": ["parameterization"]}]
            * 10
        )

        result = layer.parameterize(sample_extracted_problem())

        self.assertEqual(layer.calls, 3)
        self.assertEqual(result["attempt"], 3)
        self.assertEqual(result["missing_fields"], ["parameterization"])

    def test_prompt_exposes_tool_calls_not_inline_rules(self):
        extracted = {
            "type": "manifold_integral_scalar",
            "problem": r"\int_C x e^y\,ds,\quad C: y=x^2",
            "dimension": 1,
            "domain": r"C is the whole curve y=x^2",
        }

        prompt = build_parameterization_prompt(extracted)

        self.assertIn("parameterization_tool", prompt)
        self.assertIn('"method": "tool | explicit | unsupported"', prompt)
        self.assertIn('method="explicit"', prompt)
        self.assertIn('"dimension"', prompt)
        self.assertIn('"coordinate_count"', prompt)
        self.assertIn("graph_curve", prompt)
        self.assertNotIn("line_integral_scalar | surface_integral_scalar", prompt)
        self.assertNotIn("r(t)=", prompt)
        self.assertNotIn("Common curve cases", prompt)

    def test_unbounded_parameter_bounds_are_valid(self):
        result = {
            "dimension": 1,
            "coordinate_count": 2,
            "parameterization": {
                "parameters": ["t"],
                "components": {"x": "t", "y": "t**2"},
                "bounds": [{"variable": "t", "lower": "-inf", "upper": "inf"}],
            },
            "missing_fields": [],
        }

        self.assertEqual(_missing_parameterization_fields(result), [])
        self.assertEqual(_parameterization_dimension(result, {}), 1)
        self.assertEqual(_manifold_dimension_from_parameters(result), 1)
        self.assertEqual(_coordinate_count(result), 2)

    def test_normalize_parameterization_keeps_only_layer_fields(self):
        self.assertEqual(
            _normalize_parameterization(
                {
                    "parameters": ["t"],
                    "components": {"x": "t"},
                    "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
                    "extra": "ignored",
                }
            ),
            {
                "parameters": ["t"],
                "components": {"x": "t"},
                "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
            },
        )

    def test_graph_curve_tool_builds_unbounded_parameterization(self):
        result = apply_layer_parameterization_tool(
            {
                "name": "graph_curve",
                "args": {
                    "independent": "x",
                    "dependent": "y",
                    "expression": "x^2",
                    "parameter": "t",
                },
            }
        )

        self.assertEqual(result["dimension"], 1)
        self.assertEqual(result["coordinate_count"], 2)
        self.assertNotIn("curve", result)
        self.assertNotIn("surface", result)
        self.assertEqual(
            result["parameterization"],
            {
                "parameters": ["t"],
                "components": {"x": "t", "y": "t**2"},
                "bounds": [{"variable": "t", "lower": "-inf", "upper": "inf"}],
            },
        )

    def test_line_segment_tool_builds_modeling_problem(self):
        result = apply_layer_parameterization_tool(
            {
                "name": "line_segment",
                "args": {
                    "start": ["0", "0"],
                    "end": ["1", "2"],
                    "parameter": "t",
                },
            }
        )
        modeling_problem = build_modeling_problem("Evaluate integral.", result["parameterization"])

        self.assertIn("x=t", modeling_problem)
        self.assertIn("y=2*t", modeling_problem)
        self.assertIn("0 <= t <= 1", modeling_problem)

    def test_surface_tool_reports_coordinate_count(self):
        result = apply_layer_parameterization_tool(
            {
                "name": "graph_surface",
                "args": {
                    "dependent": "z",
                    "variables": ["x", "y"],
                    "expression": "x^2+y^2",
                    "parameters": ["u", "v"],
                },
            }
        )

        self.assertEqual(result["dimension"], 2)
        self.assertEqual(result["coordinate_count"], 3)

    def test_unsupported_tool_call_is_not_called(self):
        self.assertFalse(_is_usable_tool_call({"name": "unsupported"}))

    def test_parameterization_method_prefers_tool_when_tool_is_usable(self):
        self.assertEqual(
            _parameterization_method(
                {"method": "tool"},
                {"name": "line_segment"},
            ),
            "tool",
        )
        self.assertEqual(
            _parameterization_method(
                {"parameterization": {"parameters": ["t"]}},
                None,
            ),
            "explicit",
        )
        self.assertEqual(
            _parameterization_method(
                {"method": "tool"},
                {"name": "unsupported"},
            ),
            "unsupported",
        )

    def test_explicit_parameterization_is_valid_when_tool_does_not_cover_it(self):
        result = {
            "method": "explicit",
            "dimension": 1,
            "coordinate_count": 2,
            "parameterization": {
                "parameters": ["t"],
                "components": {"x": "cos(t)", "y": "2*sin(t)"},
                "bounds": [{"variable": "t", "lower": "0", "upper": "2*pi"}],
            },
            "missing_fields": [],
        }

        self.assertEqual(_missing_parameterization_fields(result), [])

    def test_parameterization_detail_validation_catches_bad_bounds(self):
        parameterization = {
            "parameters": ["t"],
            "components": {"x": "t", "y": "t**2"},
            "bounds": [{"variable": "u", "lower": "0", "upper": "1"}],
        }

        self.assertIn("bounds", _missing_parameterization_detail_fields(parameterization))

    def test_parameterization_detail_validation_catches_bad_expression(self):
        parameterization = {
            "parameters": ["t"],
            "components": {"x": "not valid !!!", "y": "t**2"},
            "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
        }

        self.assertIn("expressions", _missing_parameterization_detail_fields(parameterization))

    def test_report_prints_dimension_components_and_bounds_on_separate_lines(self):
        report = format_parameterization_report(
            {
                "method": "tool",
                "tool": "line_segment",
                "dimension": 1,
                "coordinate_count": 2,
                "parameterization": {
                    "parameters": ["t"],
                    "components": {"x": "t", "y": "2*t"},
                    "bounds": [{"variable": "t", "lower": "0", "upper": "1"}],
                },
            }
        )

        self.assertIn("Method: tool", report)
        self.assertIn("Tool: line_segment", report)
        self.assertIn("Manifold dimension: 1", report)
        self.assertIn("Coordinate count: 2", report)
        self.assertIn("Components:\n  x = t\n  y = 2*t", report)
        self.assertIn("Bounds:\n  0 <= t <= 1", report)


if __name__ == "__main__":
    unittest.main()
