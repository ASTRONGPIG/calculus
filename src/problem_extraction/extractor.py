import os
import re

from openai import OpenAI

from ..common import load_json_from_llm
from .validation import (
    validate_and_normalize_bounds,
    validate_and_normalize_integrand,
    validate_problem_tex,
)


class ProblemExtractor:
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

    def extract(self, vlm_output):
        result = self.extract_result(vlm_output)
        if not result["complete"]:
            missing = ", ".join(result["missing_fields"] + result["ambiguous_fields"])
            raise ValueError(f"Problem extraction incomplete: {missing}")
        return result["problem"]

    def extract_result(self, vlm_output):
        source = normalize_vlm_source(vlm_output)
        attempts = []
        previous = None
        last_result = None
        for attempt in range(1, self.max_retries + 2):
            try:
                if previous is None:
                    response = self._ask_llm(source)
                else:
                    response = self._repair_with_feedback(source, previous)
                extracted = normalize_extracted_problem(response)
            except Exception as exc:
                extracted = {
                    "type": "unsupported",
                    "complete": False,
                    "missing_fields": ["valid_json"],
                    "ambiguous_fields": [],
                    "error": str(exc),
                }

            result = build_extraction_result(extracted, source, attempt)
            attempts.append(
                {
                    "attempt": attempt,
                    "complete": result["complete"],
                    "missing_fields": list(result["missing_fields"]),
                    "ambiguous_fields": list(result["ambiguous_fields"]),
                }
            )
            result["attempts"] = attempts
            if result["complete"]:
                return result
            previous = result
            last_result = result
        return last_result

    def _ask_llm(self, source):
        prompt = build_extraction_prompt(source)

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)

    def _repair_with_feedback(self, source, extracted):
        previous_json = extracted.get("raw", extracted)
        missing = extracted.get("missing_fields", [])
        ambiguous = extracted.get("ambiguous_fields", [])
        prompt = rf"""
Repair the integral extraction JSON.
Return ONLY valid JSON with the same schema. Do not solve or invent data.
Fix these fields using only visible input: missing={missing}, ambiguous={ambiguous}.
For area, arc length, or volume without an explicit scalar integrand, use "1".
In problem, keep English outside math mode and put every formula inside \( ... \).
Do not use $...$ or \[...\].
Use Python/SymPy syntax in integrand and bounds, such as exp(x), x**2,
sqrt(x), pi, and inf. Never use TeX commands or braces in calculation fields.
Return bounds as a list of variable/lower/upper objects, ordered inner to outer.
If valid, set complete=true and clear both field lists.

Original VLM output:
Image: {source["image"]}

LaTeX:
{source["latex"]}

Text:
{source["text"]}

Raw VLM output:
{source["raw_text"]}

Previous JSON:
{previous_json}
"""

        res = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}],
        )
        return load_json_from_llm(res.choices[0].message.content)


def build_extraction_result(extracted, source, attempt=1):
    extracted = normalize_extracted_problem(extracted)
    validation = validate_extracted_problem(extracted)
    problem = validation["problem"]
    complete = validation["ok"]
    return {
        "type": extracted.get("type") or "unsupported",
        "problem": problem if complete else "",
        "partial_problem": problem,
        "integrand": extracted.get("integrand"),
        "variables": list(extracted.get("variables") or []),
        "bounds": extracted.get("bounds"),
        "raw_differential": extracted.get("raw_differential"),
        "normalized_measure": extracted.get("normalized_measure"),
        "dimension": extracted.get("dimension"),
        "domain_symbol": extracted.get("domain_symbol"),
        "domain": extracted.get("domain"),
        "region": extracted.get("region"),
        "conditions": list(extracted.get("conditions") or []),
        "complete": complete,
        "missing_fields": validation["missing_fields"],
        "ambiguous_fields": validation["ambiguous_fields"],
        "attempt": attempt,
        "raw": extracted,
        "validation": validation,
        "source": source,
    }


def build_extraction_prompt(source):
    return rf"""
Extract one complete integral problem from VLM output.
Return ONLY valid JSON. Do not solve, parameterize, or invent invisible data.
Use both LaTeX and text. Preserve all visible conditions.

"problem" must be an English TeX text fragment for direct insertion into a
LaTeX document body. Use inline math \( ... \). Do not use $...$ or \[...\].
Escape LaTeX backslashes for JSON.
All formulas, variables, equations, bounds, and math commands must be inside
\( ... \); keep English outside math mode.
Valid: Evaluate \(\int_0^1 x^2\,dx\).
Invalid: Evaluate \int_0^1 x^2\,dx.
Use Python/SymPy syntax in integrand and bounds: exp(x), x**2, sqrt(x), pi,
and inf. Never use TeX forms such as e^{{x}}, x^{{2}}, or \\frac in these fields.

Schema:
{{
  "type": "indefinite_integral | definite_integral | multiple_integral | manifold_integral_scalar | unsupported",
  "problem": "complete problem as English TeX text with inline math",
  "integrand": "... or null",
  "variables": ["x"],
  "bounds": [{{"variable": "x", "lower": "0", "upper": "1"}}],
  "raw_differential": "dx | dy | ds | dS | dA | dV | ...",
  "normalized_measure": "ordinary | planar_area | volume | arc_length | surface_area | unknown",
  "dimension": "positive integer or null",
  "domain_symbol": "C | S | D | R | ... or null",
  "domain": "full curve/surface/region description, or null",
  "region": "... or null",
  "conditions": ["preserved visible conditions"],
  "complete": true,
  "missing_fields": [],
  "ambiguous_fields": []
}}

Required:
- indefinite_integral: problem, integrand, variables.
- definite_integral: problem, integrand, variables, bounds.
- multiple_integral: problem, integrand, variables, region or bounds.
- manifold_integral_scalar: problem, integrand, dimension, normalized_measure, domain.
- For manifold_integral_scalar, curve and surface are both manifolds.
- If the problem asks for area, arc length, or volume, usually classify it as
  manifold_integral_scalar and use integrand "1" when none is explicit.
- If a curve/surface has no stated subset, use the whole curve/surface by default.
  Do not mark bounds missing for that reason.
- If required visible information is absent, set complete=false and list missing_fields.
- List bounds from the inner integral to the outer integral.
- Use bounds=null when bounds do not apply.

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
    return validate_extracted_problem(normalize_extracted_problem(extracted))["ok"]


def validate_extracted_problem(extracted):
    problem = normalize_latex_noise(
        strip_latex_output(extracted.get("problem") or extracted.get("extracted_latex") or "")
    )
    problem_type = extracted.get("type") or "unsupported"
    missing = [
        field
        for field in get_missing_fields(extracted)
        if not is_reported_field_present(extracted, field)
    ]

    if not problem:
        missing.append("problem")
    else:
        missing.extend(validate_problem_tex(problem))
    if problem_type in {
        "indefinite_integral",
        "definite_integral",
        "multiple_integral",
        "manifold_integral_scalar",
    } and not extracted.get("integrand"):
        missing.append("integrand")
    missing.extend(extracted.get("_integrand_errors") or [])
    if problem_type in {"indefinite_integral", "definite_integral", "multiple_integral"}:
        if not extracted.get("variables"):
            missing.append("variables")
    if problem_type == "definite_integral" and not extracted.get("bounds"):
        missing.append("bounds")
    if problem_type == "multiple_integral" and not (
        extracted.get("bounds") or extracted.get("region")
    ):
        missing.append("bounds_or_region")
    if problem_type == "manifold_integral_scalar":
        if not extracted.get("dimension"):
            missing.append("dimension")
        if extracted.get("normalized_measure") in {None, "", "unknown"}:
            missing.append("normalized_measure")
        if not extracted.get("domain"):
            missing.append("domain")
    if problem_type in {"definite_integral", "multiple_integral"}:
        missing.extend(extracted.get("_bounds_errors") or [])

    missing = list(dict.fromkeys(missing))
    ambiguous = list(dict.fromkeys(get_ambiguous_fields(extracted)))
    ok = (
        is_truthy_complete(extracted.get("complete"))
        and not missing
        and not ambiguous
    )
    return {
        "ok": ok,
        "source": "local_schema_validation",
        "problem": problem,
        "missing_fields": missing,
        "ambiguous_fields": ambiguous,
    }


def is_reported_field_present(extracted, field):
    aliases = {
        "problem": ("problem", "extracted_latex"),
        "integrand": ("integrand",),
        "variables": ("variables",),
        "bounds": ("bounds",),
        "region": ("region",),
        "bounds_or_region": ("bounds", "region"),
        "domain": ("domain",),
        "dimension": ("dimension",),
        "measure": ("normalized_measure",),
        "normalized_measure": ("normalized_measure",),
    }
    keys = aliases.get(str(field))
    return bool(keys and any(extracted.get(key) for key in keys))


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
    extracted["variables"] = normalize_field_list(extracted.get("variables"))
    extracted["conditions"] = normalize_field_list(extracted.get("conditions"))
    if not extracted.get("normalized_measure") and extracted.get("measure"):
        extracted["normalized_measure"] = extracted["measure"]
    if problem_type in {
        "indefinite_integral",
        "definite_integral",
        "multiple_integral",
        "manifold_integral_scalar",
    } and extracted.get("integrand") is not None:
        integrand, integrand_errors = validate_and_normalize_integrand(
            extracted["integrand"],
            extracted["variables"],
        )
        extracted["integrand"] = integrand
        extracted["_integrand_errors"] = integrand_errors
    if problem_type in {"definite_integral", "multiple_integral"} and extracted.get("bounds") is not None:
        bounds, bounds_errors = validate_and_normalize_bounds(
            extracted["bounds"],
            extracted["variables"],
        )
        extracted["bounds"] = bounds
        extracted["_bounds_errors"] = bounds_errors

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
            extracted["domain"] = (
                extracted.get("curve")
                or extracted.get("surface")
                or extracted.get("region")
            )
        measure = str(extracted.get("normalized_measure") or "")
        if not extracted.get("integrand") and measure in {
            "planar_area",
            "volume",
            "arc_length",
            "surface_area",
        }:
            extracted["integrand"] = "1"
        if not extracted.get("dimension"):
            raw = str(extracted.get("raw_differential") or "")
            if measure in {"arc_length", "line_measure"} or raw.replace(" ", "") in {"ds", "dl", "d\\ell"}:
                extracted["dimension"] = 1
            elif measure in {"planar_area", "surface_area", "surface_measure"} or raw.replace(" ", "") in {"dS", "dA", "d\\sigma"}:
                extracted["dimension"] = 2
            elif measure == "volume" or raw.replace(" ", "") == "dV":
                extracted["dimension"] = 3

    return extracted
