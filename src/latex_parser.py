import os

from openai import OpenAI
from PIL import Image
from pix2tex.cli import LatexOCR

from .text_ocr import TextOCR


class LatexIntegralParser:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="Qwen3-235B-A22B-Instruct-2507",
    ):
        self.ocr_model = LatexOCR()
        self.text_ocr = TextOCR()
        self.llm = OpenAI(
            api_key=api_key or os.getenv("API_KEY"),
            base_url=base_url or os.getenv("API_URL"),
        )
        self.model = model

    def image_to_latex(self, image_path):
        img = Image.open(image_path)
        return self.ocr_model(img)

    def image_to_text(self, image_path):
        return self.text_ocr.recognize(image_path)

    def image_to_problem(self, image_path):
        latex_text = self.image_to_latex(image_path)
        return {
            "latex": latex_text,
            "formula_candidate": self._extract_formula_candidate(latex_text),
            "text": self.image_to_text(image_path),
            "text_ocr_engine": self.text_ocr.engine_name,
            "text_ocr_reasons": self.text_ocr.unavailable_reasons,
        }

    def parse_with_llm(self, latex_text, text=""):
        formula_candidate = self._extract_formula_candidate(latex_text)
        prompt = f"""
You are a mathematical modeling parser for an integral calculator.
Return ONLY valid JSON. Do not wrap JSON in markdown.
Do NOT solve the integral. Do NOT return an answer, solution, or final_result.

Formula OCR:
{latex_text}

Primary formula candidate:
{formula_candidate}

Text OCR:
{text}

Types:
- multiple_integral: ordinary one-variable, double, triple, or n-fold integrals using dx/dy/dz differentials.
- line_integral_scalar: first-kind line integral with ds.
- surface_integral_scalar: first-kind surface integral with dS.
- unsupported: insufficient or ambiguous information.

Always include:
- type
- strategy
- confidence
- missing_info
- integrand, unless type is unsupported

Priority rules:
- Simple ordinary integrals must stay simple.
- For ordinary dx/dy/dz integrals, use type "multiple_integral", strategy "direct", and an "integrals" list.
- Do not use parameterization_tool for ordinary dx/dy/dz integrals.
- Use parameterization_tool only for ds or dS problems.

Optional local tools:
- line_segment: {{"name":"line_segment","args":{{"start":["0","0"],"end":["1","2"],"parameter":"t"}}}}
- circle_curve: {{"name":"circle_curve","args":{{"radius":"1","lower":"0","upper":"2*pi","parameter":"t"}}}}
- graph_surface_unit_disk: {{"name":"graph_surface_unit_disk","args":{{"z":"x**2+y**2","radius":"1"}}}}
- sphere_surface: {{"name":"sphere_surface","args":{{"radius":"2","part":"full"}}}}

Use python expressions: x**2, sin(x), exp(-x**2), sqrt(x), pi.
Convert e^y to exp(y), never x*y.
Use formula OCR for integrand and differentials.
Use text OCR for curve/surface/region/bounds descriptions.
For Chinese OCR text, infer common math words such as curve, surface, line segment, sphere, upper half, first-kind line integral, first-kind surface integral.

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
            messages=[{"role": "user", "content": prompt}],
        )

        return res.choices[0].message.content

    @staticmethod
    def _extract_formula_candidate(latex_text):
        integral_markers = [
            "\\iiint",
            "\\iint",
            "\\int",
            "∭",
            "∬",
            "∫",
        ]
        positions = [
            latex_text.rfind(marker)
            for marker in integral_markers
            if latex_text.rfind(marker) != -1
        ]
        if not positions:
            return latex_text

        return latex_text[min(positions):].strip()
