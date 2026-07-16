import os
import re

from openai import OpenAI

from ..common import load_json_from_llm


class ProblemExtractor:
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

    def extract(self, vlm_output):
        result = self.extract_result(vlm_output)
        if not result["complete"]:
            missing = ", ".join(result["missing_fields"] + result["ambiguous_fields"])
            raise ValueError(f"Problem extraction incomplete: {missing}")
        return result["problem"]

    def extract_result(self, vlm_output):
        source = normalize_vlm_source(vlm_output)
        extracted = normalize_extracted_problem(self._ask_llm(source))
        if not is_extracted_complete(extracted):
            repaired = normalize_extracted_problem(self._repair_with_feedback(source, extracted))
            if is_extracted_complete(repaired) or len(get_missing_fields(repaired)) <= len(get_missing_fields(extracted)):
                extracted = repaired

        problem = normalize_latex_noise(
            strip_latex_output(extracted.get("problem") or extracted.get("extracted_latex") or "")
        )
        missing_fields = get_missing_fields(extracted)
        ambiguous_fields = get_ambiguous_fields(extracted)
        if not problem and "problem" not in missing_fields:
            missing_fields.append("problem")
        complete = is_truthy_complete(extracted.get("complete")) and bool(problem) and not missing_fields and not ambiguous_fields
        return {
            "type": extracted.get("type") or "unsupported",
            "problem": problem if complete else "",
            "partial_problem": problem,
            "complete": complete,
            "missing_fields": missing_fields,
            "ambiguous_fields": ambiguous_fields,
            "confidence": extracted.get("confidence"),
            "raw": extracted,
            "validation": {
                "ok": complete,
                "source": "llm_self_report",
                "missing_fields": missing_fields,
                "ambiguous_fields": ambiguous_fields,
            },
            "source": source,
        }

    def _ask_llm(self, source):
        prompt = build_extraction_prompt(source)

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)

    def _repair_with_feedback(self, source, extracted):
        prompt = f"""
You are repairing the problem-extraction layer output.

Return ONLY valid JSON using the same schema as before.
Do not solve the problem and invent missing information.
Recover missing manifold, curve, surface, region, bound, text condition, or
parameter condition from the original VLM output if present.
For a manifold integral, if only a curve/surface equation is given and no
subset is stated, treat it as the whole curve/surface. Do not mark bounds
missing for that reason; convergence is handled later.
If the previous JSON marked information as missing but the original VLM output contains it,
move that information into problem, domain, region, bounds, or conditions as appropriate.
If all required information is present, set complete=true, missing_fields=[], and ambiguous_fields=[].

Original VLM output:
Image: {source["image"]}

LaTeX:
{source["latex"]}

Text:
{source["text"]}

Raw VLM output:
{source["raw_text"]}

Previous JSON:
{extracted}
"""

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)


def build_extraction_prompt(source):
    return rf"""
Extract one complete integral problem from VLM output.
Return ONLY valid JSON. Do not solve, parameterize, or infer invisible data.
Use both LaTeX and text; preserve all visible conditions.
The "problem" field must be a TeX text fragment for direct insertion into a
LaTeX document body. Use English prose. Use inline math \( ... \) for formulas.
Do not use $...$, \[...\], or Chinese text in "problem".
Because this is JSON, escape every LaTeX backslash as "\\". For example, write
"\\(\\int_C e^y\\,ds\\)" in JSON, not "\(\int_C e^y\,ds\)".

Schema:
{{
  "type": "indefinite_integral | definite_integral | multiple_integral | manifold_integral_scalar | unsupported",
  "problem": "complete problem as English TeX text with inline math",
  "integrand": "... or null",
  "variables": ["x"],
  "bounds": "... or null",
  "raw_differential": "dx | dy | ds | dS | dA | dV | ...",
  "normalized_measure": "ordinary | planar_area | volume | arc_length | surface_area | unknown",
  "dimension": "1 | 2 | null",
  "domain_symbol": "C | S | D | R | ... or null",
  "domain": "full curve/surface/region description, or null",
  "region": "... or null",
  "conditions": ["preserved visible conditions"],
  "complete": true,
  "missing_fields": [],
  "ambiguous_fields": [],
  "confidence": 0.0
}}

Required:
- indefinite_integral: problem, integrand, variables.
- definite_integral: problem, integrand, variables, bounds.
- multiple_integral: problem, integrand, variables, region or bounds.
- manifold_integral_scalar: problem, integrand, dimension, measure, domain.

- If a curve/surface equation is given without a subset, use the whole curve/surface by default. Do not mark bounds missing; divergence is handled later.

If required visible information is absent, set complete=false and list missing_fields.

VLM output:
Image: {source["image"]}
LaTeX:
{source["latex"]}
Text:
{source["text"]}
Raw:
{source["raw_text"]}
"""


def strip_latex_output(text):
    text = str(text).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.startswith("latex\n"):
        text = text[len("latex\n"):].strip()
    return text


def normalize_latex_noise(text):
    text = str(text)
    text = normalize_tex_backslashes(text)
    text = re.sub(r"(?<![A-Za-z\\])i\s*n\s*f(?![A-Za-z])", r"\\infty", text)
    text = re.sub(r"(?<![A-Za-z\\])inf(?![A-Za-z])", r"\\infty", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![A-Za-z\\])e\s*x\s*p\s*\(", r"\\exp(", text)
    return text


def normalize_tex_backslashes(text):
    # LLMs sometimes over-escape LaTeX inside JSON, leaving actual "\\(" or
    # "\\iint" in the parsed string. Collapse only LaTeX command escapes, not
    # bare TeX line breaks.
    return re.sub(r"\\\\+(?=[A-Za-z()[\],;:!])", r"\\", str(text))


def normalize_vlm_source(vlm_output):
    if isinstance(vlm_output, dict):
        latex = (
            vlm_output.get("latex")
            or vlm_output.get("formula")
            or ""
        )
        text = vlm_output.get("text") or ""
        raw_text = vlm_output.get("raw_text") or ""
        image = vlm_output.get("image") or ""
    else:
        latex = str(vlm_output or "")
        text = ""
        raw_text = latex
        image = ""

    return {
        "image": str(image),
        "latex": str(latex),
        "text": str(text),
        "raw_text": str(raw_text),
    }


def is_extracted_complete(extracted):
    problem = strip_latex_output(extracted.get("problem") or extracted.get("extracted_latex") or "")
    return (
        is_truthy_complete(extracted.get("complete"))
        and bool(problem.strip())
        and not get_missing_fields(extracted)
        and not get_ambiguous_fields(extracted)
    )


def is_truthy_complete(value):
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "complete"}
    if value is None:
        return False
    return bool(value)


def get_missing_fields(extracted):
    return normalize_field_list(extracted.get("missing_fields") or extracted.get("missing_info") or [])


def get_ambiguous_fields(extracted):
    return normalize_field_list(extracted.get("ambiguous_fields") or [])


def normalize_field_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        if not value.strip():
            return []
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def normalize_extracted_problem(extracted):
    extracted = dict(extracted or {})
    problem_type = extracted.get("type")

    if problem_type == "line_integral_scalar":
        extracted["type"] = "manifold_integral_scalar"
        extracted.setdefault("dimension", 1)
        extracted.setdefault("normalized_measure", "arc_length")
        extracted.setdefault("domain", extracted.get("curve"))
    elif problem_type == "surface_integral_scalar":
        extracted["type"] = "manifold_integral_scalar"
        extracted.setdefault("dimension", 2)
        extracted.setdefault("normalized_measure", "surface_area")
        extracted.setdefault("domain", extracted.get("surface"))
    if extracted.get("type") == "manifold_integral_scalar":
        if not extracted.get("domain"):
            extracted["domain"] = extracted.get("curve") or extracted.get("surface")
        if not extracted.get("dimension"):
            measure = str(extracted.get("normalized_measure") or "")
            raw = str(extracted.get("raw_differential") or "")
            if measure in {"arc_length", "line_measure"} or raw.replace(" ", "") in {"ds", "dl", "d\\ell"}:
                extracted["dimension"] = 1
            elif measure in {"surface_area", "surface_measure"} or raw.replace(" ", "") in {"dS", "dA", "d\\sigma"}:
                extracted["dimension"] = 2

    return extracted
