import os

from openai import OpenAI

from ..common import load_json_from_llm

from ..vlm import QwenVLLayer
from ..parameterization import ParameterizationLayer
from ..problem_extraction import ProblemExtractor
from .normalizer import model_needs_repair, normalize_modeled_problem


class LatexIntegralParser:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="DeepSeek-V4-Flash",
        vlm_layer=None,
        extractor=None,
        parameterizer=None,
    ):
        self.vlm_layer = vlm_layer or QwenVLLayer()
        self.extractor = extractor or ProblemExtractor(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.parameterizer = parameterizer or ParameterizationLayer(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.llm = OpenAI(
            api_key=api_key or os.getenv("API_KEY"),
            base_url=base_url or os.getenv("API_URL"),
        )
        self.model = model

    def image_to_latex(self, image_path):
        return self.vlm_layer.image_to_latex(image_path)

    def image_to_problem(self, image_path):
        return self.vlm_layer.read_image(image_path).to_problem_dict()

    def extract_problem(self, vlm_output):
        return self.extractor.extract(vlm_output)

    def extract_problem_result(self, vlm_output):
        return self.extractor.extract_result(vlm_output)

    def parameterize_problem_result(self, extracted):
        return self.parameterizer.parameterize(extracted)

    def parse_with_llm(self, latex_text, text="", problem_type=None):
        prompt = f"""
You are a mathematical modeling parser for an integral calculator.
Return ONLY valid JSON. Do not wrap JSON in markdown.
Do NOT solve the integral. Do NOT return an answer, solution, or final_result.

Extracted LaTeX problem:
{latex_text}
Upstream problem type: {problem_type or "unknown"}
Treat this upstream classification as authoritative when it is not "unknown".


Types:
- multiple_integral: ordinary one-variable, double, triple, or n-fold integrals using dx/dy/dz differentials.
- line_integral_scalar: first-kind line integral with ds.
- surface_integral_scalar: first-kind surface integral with dS.
- unsupported: insufficient or ambiguous information.

Always include: type, strategy, confidence, missing_info, and integrand unless unsupported.

Priority rules:
- Simple ordinary integrals must stay simple.
- For ordinary dx/dy/dz integrals, use type "multiple_integral", strategy "direct", and an "integrals" list.
- Do not use parameterization_tool for ordinary dx/dy/dz integrals.
- An indefinite_integral intentionally has no bounds. Missing bounds are valid and must not appear in missing_info.
- For an indefinite_integral, set lower and upper to null for every integration variable.
- Use parameterization_tool only for ds or dS problems.

Optional local tools:
- line_segment: {{"name":"line_segment","args":{{"start":["0","0"],"end":["1","2"],"parameter":"t"}}}}
- circle_curve: {{"name":"circle_curve","args":{{"radius":"1","lower":"0","upper":"2*pi","parameter":"t"}}}}
- graph_surface_unit_disk: {{"name":"graph_surface_unit_disk","args":{{"z":"x**2+y**2","radius":"1"}}}}
- sphere_surface: {{"name":"sphere_surface","args":{{"radius":"2","part":"full"}}}}

Use python expressions: x**2, sin(x), exp(-x**2), sqrt(x), atan(x), pi.
Convert e^y to exp(y); never interpret exponentiation as multiplication.
Use the extracted LaTeX problem for integrand, differentials, curve/surface/region, and bounds.
Except for indefinite integrals, return unsupported when required curve/surface/region/bounds information is absent.

Ordinary integral example:
{{
  "type": "multiple_integral",
  "strategy": "direct",
  "confidence": 0.95,
  "missing_info": [],
  "integrand": "sin(x)",
  "integrals": [
    {{"variable": "x", "lower": "0", "upper": "pi"}}
  ]
}}

Indefinite integral example:
{{
  "type": "multiple_integral",
  "strategy": "direct",
  "confidence": 0.95,
  "missing_info": [],
  "integrand": "x**3",
  "integrals": [
    {{"variable": "x", "lower": null, "upper": null}}
  ]
}}

Line integral tool example:
{{
  "type": "line_integral_scalar",
  "strategy": "line_segment",
  "confidence": 0.95,
  "missing_info": [],
  "integrand": "exp(y)",
  "parameterization_tool": {{
    "name": "line_segment",
    "args": {{"start": ["0", "0"], "end": ["1", "2"], "parameter": "t"}}
  }}
}}

Explicit curve example:
{{
  "type": "line_integral_scalar",
  "strategy": "explicit_curve",
  "confidence": 0.95,
  "missing_info": [],
  "integrand": "x*y",
  "curve": {{
    "parameter": "t",
    "components": {{"x": "t", "y": "t**2"}},
    "lower": "0",
    "upper": "1"
  }}
}}

Surface integral tool example:
{{
  "type": "surface_integral_scalar",
  "strategy": "polar_graph_surface",
  "confidence": 0.95,
  "missing_info": [],
  "integrand": "z",
  "parameterization_tool": {{
    "name": "graph_surface_unit_disk",
    "args": {{"z": "x**2+y**2", "radius": "1"}}
  }}
}}
"""

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )

        data = normalize_modeled_problem(
            load_json_from_llm(res.choices[0].message.content),
            problem_type,
        )
        if model_needs_repair(data, problem_type):
            data = normalize_modeled_problem(
                self._repair_model(latex_text, problem_type, data),
                problem_type,
            )
        return data

    def _repair_model(self, latex_text, problem_type, previous):
        prompt = f"""
Repair this integral-modeling JSON.
Return ONLY valid JSON. Do not solve the integral.

Upstream problem type: {problem_type}
Extracted LaTeX problem:
{latex_text}

Previous invalid JSON:
{previous}

For an indefinite_integral:
- Missing bounds are expected and are not missing information.
- Use type "multiple_integral" and strategy "direct".
- Return the integrand as a Python expression.
- Return each integration variable in "integrals".
- Set lower and upper to null.
- Set missing_info to [].
"""

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)
