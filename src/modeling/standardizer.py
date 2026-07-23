from copy import deepcopy

import sympy as sp

from .gram import gram_integrand
from .simplification import simplify_integrand_with_bounds
from .sympy_utils import parse_model_expression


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

    modeled = {
        "type": "multiple_integral",
        "strategy": "direct",
        "missing_info": [],
        "integrand": str(integrand),
        "integrals": integrals,
        "source_type": extracted.get("type"),
    }
    modeled["integrand"] = simplify_integrand_with_bounds(
        modeled["integrand"], modeled["integrals"]
    )
    return modeled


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

    modeled = {
        "type": "multiple_integral",
        "strategy": "gram_manifold",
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
    modeled["integrand"] = simplify_integrand_with_bounds(
        modeled["integrand"], modeled["integrals"]
    )
    return modeled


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
        normalized = []
        for item in bounds:
            normalized_item = normalize_bound_item(item)
            if normalized_item is not None:
                normalized.append(normalized_item)
        return order_integrals_by_bound_dependencies(normalized)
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
        return order_integrals_by_bound_dependencies(normalized)
    return []


def order_integrals_by_bound_dependencies(integrals):
    """Place inner integrals before variables referenced by their bounds."""
    variables = [item["variable"] for item in integrals]
    if len(variables) < 2 or len(set(variables)) != len(variables):
        return integrals

    symbols = {name: sp.Symbol(name) for name in variables}
    dependencies = {name: set() for name in variables}
    for item in integrals:
        variable = item["variable"]
        for field in ("lower", "upper"):
            value = item.get(field)
            if value is None:
                continue
            try:
                expression = parse_model_expression(value, symbols)
            except (TypeError, ValueError, SyntaxError):
                continue
            dependencies[variable].update(
                str(symbol)
                for symbol in expression.free_symbols
                if str(symbol) in dependencies and str(symbol) != variable
            )

    # If r's bound contains theta, r is the inner variable: r -> theta.
    indegree = {name: 0 for name in variables}
    for outer_variables in dependencies.values():
        for outer_variable in outer_variables:
            indegree[outer_variable] += 1

    ready = [name for name in variables if indegree[name] == 0]
    ordered = []
    while ready:
        selected = ready.pop(0)
        ordered.append(selected)
        for outer_variable in variables:
            if outer_variable not in dependencies[selected]:
                continue
            indegree[outer_variable] -= 1
            if indegree[outer_variable] == 0:
                ready.append(outer_variable)

    if len(ordered) != len(variables):
        return integrals

    by_variable = {item["variable"]: item for item in integrals}
    return [by_variable[variable] for variable in ordered]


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
        "missing_info": list(dict.fromkeys(missing_info)),
    }
