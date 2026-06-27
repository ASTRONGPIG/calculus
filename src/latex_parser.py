import os

from openai import OpenAI
from PIL import Image
from pix2tex.cli import LatexOCR


class LatexIntegralParser:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="Qwen3-235B-A22B-Instruct-2507",
    ):
        self.ocr_model = LatexOCR()
        self.llm = OpenAI(
            api_key=api_key or os.getenv("API_KEY"),
            base_url=base_url or os.getenv("API_URL"),
        )
        self.model = model

    def image_to_latex(self, image_path):
        img = Image.open(image_path)
        return self.ocr_model(img)

    def parse_with_llm(self, latex_text):
        prompt = f"""
You are a math parser.

Convert the following LaTeX integral or words into JSON.

Return ONLY JSON.

Input:
{latex_text}

Output format:
{{
  "type": "definite_integral or indefinite_integral",
  "variable": "x",
  "lower": "-inf or number or null",
  "upper": "inf or number or null",
  "integrand": "expression in python style"
}}
"""

        res = self.llm.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )

        return res.choices[0].message.content
