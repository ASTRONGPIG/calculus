import os

from openai import OpenAI

from ..common import load_json_from_llm
from .tools import can_parse_parameterization
from .tools import apply_layer_parameterization_tool, build_modeling_problem


class ParameterizationLayer:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="DeepSeek-V4-Flash",
        max_retries=2,
    ):
        self.llm = OpenAI(
            api_key=api_key or os.getenv("API_KEY"),
            base_url=base_url or os.getenv("API_URL"),
        )
        self.model = model
        self.max_retries = max(0, int(max_retries))

    def parameterize(self, extracted):
        problem_type = extracted.get("type")
        if problem_type != "manifold_integral_scalar":
            return {
                "requires_parameterization": False,
                "type": problem_type,
                "problem": extracted["problem"],
                "modeling_problem": extracted["problem"],
                "parameterization": None,
                "missing_fields": [],
            }

        attempt_records = []
        last_parameterized = None
        max_attempts = self.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            previous = attempt_records[-1] if attempt_records else None
            result = self._ask_llm(extracted, previous=previous)
            parameterized = _build_parameterized_result(extracted, result)
            parameterized["attempt"] = attempt
            attempt_records.append(_attempt_record(parameterized))
            if not parameterized["missing_fields"]:
                parameterized["attempts"] = attempt_records
                return parameterized
            last_parameterized = parameterized

        last_parameterized["attempts"] = attempt_records
        return last_parameterized

    def _ask_llm(self, extracted, previous=None):
        prompt = build_parameterization_prompt(extracted, previous=previous)
        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)


def _build_parameterized_result(extracted, result):
    tool = result.get("parameterization_tool")
    method = _parameterization_method(result, tool)
    tool_name = _tool_name(tool) if method == "tool" else None
    if _is_usable_tool_call(tool):
        tool_result = apply_layer_parameterization_tool(tool)
        result = {**result, **tool_result}
    result["parameterization"] = _normalize_parameterization(
        result.get("parameterization")
    )
    missing = _missing_parameterization_fields(result)
    dimension = _parameterization_dimension(result, extracted)
    coordinate_count = _coordinate_count(result)
    modeling_problem = (
        result.get("modeling_problem")
        or result.get("parameterized_problem")
        or build_modeling_problem(extracted["problem"], result.get("parameterization"))
    )
    return {
        "requires_parameterization": True,
        "method": method,
        "tool": tool_name,
        "dimension": dimension,
        "coordinate_count": coordinate_count,
        "problem": extracted["problem"],
        "modeling_problem": modeling_problem,
        "parameterization": result.get("parameterization"),
        "missing_fields": missing,
        "raw": result,
    }


def _attempt_record(parameterized):
    return {
        "attempt": parameterized.get("attempt"),
        "method": parameterized.get("method"),
        "tool": parameterized.get("tool"),
        "missing_fields": list(parameterized.get("missing_fields") or []),
    }


def build_parameterization_prompt(extracted, previous=None):
    feedback = ""
    if previous:
        feedback = f"""

Previous attempt failed validation.
Missing fields: {previous["missing_fields"]}
Previous method: {previous.get("method")}
Previous tool: {previous.get("tool") or "<none>"}
Do not repeat the same invalid structure. If no tool exactly matches, use
method="explicit" and provide parameters, components, and bounds directly.
"""

    return f"""
You are the parameterization layer for an integral calculator.

Input is a complete extracted scalar manifold integral problem. Choose one local
tool and extract its arguments. Do not solve the integral.

Return ONLY valid JSON.

JSON schema:
{{
  "method": "tool | explicit | unsupported",
  "dimension": "manifold dimension",
  "coordinate_count": "number of original coordinates, e.g. x,y,z is 3",
  "parameterization_tool": {{"name": "...", "args": {{}}}},
  "parameterization": {{
    "parameters": ["t"],
    "components": {{"x": "...", "y": "...", "z": "..."}},
    "bounds": [{{"variable": "t", "lower": "...", "upper": "..."}}]
  }},
  "missing_fields": [],
  "confidence": 0.0
}}

Prefer method="tool" when a local tool exactly matches the geometry. If no tool
matches but you can parameterize the manifold, use method="explicit" and fill
parameterization directly. Use method="unsupported" only when the geometric
object or parameter range is missing or genuinely ambiguous.

Tools:
- line_segment args: {{"start":["x0","y0"],"end":["x1","y1"],"parameter":"t"}}
- circle_curve args: {{"radius":"R","lower":"0","upper":"2*pi","parameter":"t"}}
- graph_curve args: {{"independent":"x","dependent":"y","expression":"f(x)","parameter":"t","lower":"-inf","upper":"inf"}}
- graph_surface args: {{"dependent":"z","variables":["x","y"],"expression":"f(x,y)","parameters":["u","v"],"bounds":[{{"variable":"u","lower":"...","upper":"..."}},{{"variable":"v","lower":"...","upper":"..."}}]}}
- graph_surface_unit_disk args: {{"z":"f(x,y)","radius":"1","radial_parameter":"r","angle_parameter":"theta"}}
- sphere_surface args: {{"radius":"R","part":"full|upper","polar_parameter":"phi","angle_parameter":"theta"}}

Use Python/SymPy-style expressions: sin(t), cos(t), sqrt(t), pi, t**2.
Use "-inf" and "inf" for unbounded whole curves/surfaces. If unsupported, do
not return parameterization_tool or parameterization; set missing_fields.

Extraction result:
{extracted}
{feedback}
"""


def _missing_parameterization_fields(result):
    missing = list(result.get("missing_fields") or [])
    if result.get("type") == "unsupported" or result.get("dimension") == "unsupported":
        return list(dict.fromkeys(missing or ["parameterization"]))
    parameterization = result.get("parameterization") or {}
    if not parameterization:
        missing.append("parameterization")
        return list(dict.fromkeys(missing))
    if not parameterization.get("components"):
        missing.append("components")
    if not parameterization.get("bounds"):
        missing.append("bounds")
    if _manifold_dimension_from_parameters(result) != _parameterization_dimension(result, {}):
        missing.append("dimension")
    missing.extend(_missing_parameterization_detail_fields(parameterization))
    return list(dict.fromkeys(missing))


def _missing_parameterization_detail_fields(parameterization):
    missing = []
    parameters = list(parameterization.get("parameters") or [])
    components = parameterization.get("components") or {}
    bounds = list(parameterization.get("bounds") or [])
    bound_variables = [item.get("variable") for item in bounds if isinstance(item, dict)]

    if parameters and sorted(bound_variables) != sorted(parameters):
        missing.append("bounds")
    if components and bounds and not can_parse_parameterization(parameterization):
        missing.append("expressions")
    return missing


def _normalize_parameterization(parameterization):
    if not parameterization:
        return parameterization
    return {
        key: parameterization[key]
        for key in ("parameters", "components", "bounds")
        if key in parameterization
    }


def _parameterization_dimension(result, extracted):
    parameterization = result.get("parameterization") or {}
    parameters = parameterization.get("parameters") or []
    if parameters:
        return len(parameters)
    dimension = result.get("dimension") or extracted.get("dimension")
    try:
        return int(dimension)
    except (TypeError, ValueError):
        return None


def _manifold_dimension_from_parameters(result):
    parameterization = result.get("parameterization") or {}
    parameters = parameterization.get("parameters") or []
    if parameters:
        return len(parameters)
    count = result.get("dimension")
    try:
        return int(count)
    except (TypeError, ValueError):
        return None


def _coordinate_count(result):
    parameterization = result.get("parameterization") or {}
    components = parameterization.get("components") or {}
    if components:
        return len(components)
    count = result.get("coordinate_count")
    try:
        return int(count)
    except (TypeError, ValueError):
        return None


def _is_usable_tool_call(tool):
    if not tool:
        return False
    name = _tool_name(tool)
    return bool(name) and name not in {"unsupported", "none", "null"}


def _tool_name(tool):
    if not tool:
        return ""
    return str(tool.get("name") or "").strip()


def _parameterization_method(result, tool):
    method = str(result.get("method") or "").strip().lower()
    if method == "tool":
        if _is_usable_tool_call(tool):
            return "tool"
        if result.get("parameterization"):
            return "explicit"
        return "unsupported"
    if method in {"explicit", "unsupported"}:
        return method
    if _is_usable_tool_call(tool):
        return "tool"
    if result.get("parameterization"):
        return "explicit"
    return "unsupported"
