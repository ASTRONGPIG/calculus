from copy import deepcopy

from .gram import gram_integrand


ORDINARY_TYPES = {
    "indefinite_integral",
    "definite_integral",
    "multiple_integral",
}


def model_problem(extracted, parameterized=None):
    if parameterized and parameterized.get("requires_parameterization"):
        return model_manifold_integral(extracted, parameterized)
    if extracted.get("type") in ORDINARY_TYPES:
        return model_ordinary_integral(extracted)
    return unsupported_model(["unsupported problem type"])


def model_ordinary_integral(extracted):
    missing = []
    integrand = extracted.get("integrand")
    if not integrand:
        missing.append("integrand")

    integrals = normalize_integrals(extracted)
    if not integrals:
        missing.append("bounds" if extracted.get("type") != "indefinite_integral" else "variables")

    if missing:
        return unsupported_model(missing)

    return {
        "type": "multiple_integral",
        "strategy": "direct",
        "confidence": extracted.get("confidence", 1.0),
        "missing_info": [],
        "integrand": str(integrand),
        "integrals": integrals,
        "source_type": extracted.get("type"),
    }


def model_manifold_integral(extracted, parameterized):
    missing = []
    integrand = extracted.get("integrand")
    if not integrand:
        missing.append("integrand")

    parameterization = parameterized.get("parameterization") or {}
    for field in ("parameters", "components", "bounds"):
        if not parameterization.get(field):
            missing.append(field)

    if missing:
        return unsupported_model(missing)

    return {
        "type": "multiple_integral",
        "strategy": "gram_manifold",
        "confidence": min_confidence(extracted.get("confidence"), parameterized.get("confidence")),
        "missing_info": [],
        "integrand": gram_integrand(integrand, parameterization),
        "integrals": normalize_bounds(parameterization["bounds"]),
        "metadata": {
            "dimension": parameterized.get("dimension"),
            "coordinate_count": parameterized.get("coordinate_count"),
            "parameters": list(parameterization["parameters"]),
            "components": deepcopy(parameterization["components"]),
        },
    }


def normalize_integrals(extracted):
    if extracted.get("integrals"):
        return normalize_bounds(extracted["integrals"])

    variables = list(extracted.get("variables") or [])
    if extracted.get("type") == "indefinite_integral":
        return [
            {"variable": variable, "lower": None, "upper": None}
            for variable in variables
        ]

    bounds = extracted.get("bounds") or extracted.get("region")
    if not bounds:
        return []

    normalized = normalize_bounds(bounds)
    if normalized:
        return normalized

    if len(variables) == 1 and isinstance(bounds, dict):
        lower = bounds.get("lower")
        upper = bounds.get("upper")
        if lower is not None and upper is not None:
            return [{"variable": variables[0], "lower": lower, "upper": upper}]

    return []


def normalize_bounds(bounds):
    if isinstance(bounds, list):
        return [
            normalize_bound_item(item)
            for item in bounds
            if normalize_bound_item(item) is not None
        ]
    if isinstance(bounds, tuple):
        return normalize_bounds(list(bounds))
    if isinstance(bounds, dict):
        if {"variable", "lower", "upper"} <= set(bounds):
            item = normalize_bound_item(bounds)
            return [item] if item else []
        normalized = []
        for variable, value in bounds.items():
            if isinstance(value, dict):
                lower = value.get("lower")
                upper = value.get("upper")
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                lower, upper = value
            else:
                continue
            normalized.append({"variable": str(variable), "lower": lower, "upper": upper})
        return normalized
    return []


def normalize_bound_item(item):
    if not isinstance(item, dict):
        return None
    variable = item.get("variable")
    if not variable:
        return None
    return {
        "variable": str(variable),
        "lower": item.get("lower"),
        "upper": item.get("upper"),
    }


def unsupported_model(missing_info):
    return {
        "type": "unsupported",
        "strategy": "modeling_failed",
        "confidence": 0.0,
        "missing_info": list(dict.fromkeys(missing_info)),
    }


def min_confidence(*values):
    numeric = []
    for value in values:
        if value is None:
            continue
        try:
            numeric.append(float(value))
        except (TypeError, ValueError):
            pass
    return min(numeric) if numeric else 1.0
