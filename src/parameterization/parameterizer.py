import os

from openai import OpenAI

from ..common import load_json_from_llm


class ParameterizationLayer:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="DeepSeek-V4-Flash",
    ):
        self.llm = OpenAI(
            api_key=api_key or os.getenv("API_KEY"),
            base_url=base_url or os.getenv("API_URL"),
        )
        self.model = model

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

        result = self._ask_llm(extracted)
        missing = _missing_parameterization_fields(result)
        modeling_problem = result.get("modeling_problem") or result.get("parameterized_problem") or extracted["problem"]
        return {
            "requires_parameterization": True,
            "type": result.get("type") or problem_type,
            "problem": extracted["problem"],
            "modeling_problem": modeling_problem,
            "parameterization": result.get("parameterization"),
            "missing_fields": missing,
            "raw": result,
        }

    def _ask_llm(self, extracted):
        prompt = build_parameterization_prompt(extracted)
        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)


def build_parameterization_prompt(extracted):
    return f"""
You are the parameterization layer for an integral calculator.

Input is a complete extracted scalar manifold integral problem. It may be a curve
integral or a surface integral. Your job is to choose a convenient
parameterization. Do not solve the integral.

Return ONLY valid JSON.

JSON schema:
{{
  "type": "line_integral_scalar | surface_integral_scalar | unsupported",
  "modeling_problem": "same problem plus explicit parameterization in LaTeX",
  "parameterization": {{
    "kind": "curve | surface",
    "parameters": ["t"] or ["u", "v"],
    "components": {{"x": "...", "y": "...", "z": "..."}},
    "bounds": [
      {{"variable": "t", "lower": "0", "upper": "1"}}
    ]
  }},
  "missing_fields": [],
  "confidence": 0.0
}}

Rules:
- If dimension is 1, output type line_integral_scalar and a curve parameterization.
- If dimension is 2, output type surface_integral_scalar and a surface parameterization.
- Preserve the original integrand and domain.
- Use Python/SymPy-style expressions in parameterization components: sin(t), cos(t), sqrt(...), pi.
- Common curve cases:
  - line segment from (a,b) to (c,d): r(t)=(a,b)+t((c,d)-(a,b)), 0<=t<=1.
  - circle x^2+y^2=R^2: x=R*cos(t), y=R*sin(t), 0<=t<=2*pi, unless the problem specifies an arc.
  - whole graph curve y=f(x): x=t, y=f(t), -inf<=t<=inf.
- Common surface cases:
  - graph z=f(x,y): use x=u, y=v, z=f(u,v), with the stated region.
  - whole graph surface z=f(x,y): x=u, y=v, z=f(u,v), -inf<=u<=inf, -inf<=v<=inf.
  - sphere x^2+y^2+z^2=R^2: use spherical coordinates if the part is clear.
- If a curve/surface equation is given without a subset, parameterize the whole curve/surface.
- Use "-inf" and "inf" for unbounded parameter limits.
- Return unsupported only when the geometric object itself is missing or genuinely ambiguous.

Extraction result:
{extracted}
"""


def _missing_parameterization_fields(result):
    missing = list(result.get("missing_fields") or [])
    if result.get("type") == "unsupported":
        return missing or ["parameterization"]
    parameterization = result.get("parameterization") or {}
    if not parameterization:
        missing.append("parameterization")
        return missing
    if not parameterization.get("components"):
        missing.append("components")
    if not parameterization.get("bounds"):
        missing.append("bounds")
    return list(dict.fromkeys(missing))
