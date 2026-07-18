import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

ALIASES = {
    "e": sp.E,
    "inf": sp.oo,
    "ln": sp.log,
}


def validate_and_normalize_integrand(integrand, variables):
    symbols = {str(name): sp.Symbol(str(name)) for name in variables}
    try:
        expression = parse_sympy_expression(integrand, symbols)
    except Exception:
        return integrand, ["integrand.expression"]
    if not isinstance(expression, sp.Expr):
        return integrand, ["integrand.expression"]
    return sp.sstr(expression), []


def validate_and_normalize_bounds(bounds, variables):
    normalized = normalize_bounds_structure(bounds)
    if normalized is None:
        return bounds, ["bounds.structure"]

    variable_names = [str(variable) for variable in variables]
    symbols = {name: sp.Symbol(name) for name in variable_names}
    parsed_bounds = []
    errors = []

    for index, item in enumerate(normalized):
        variable = str(item.get("variable") or "")
        if not variable or variable not in symbols:
            errors.append(f"bounds[{index}].variable")

        parsed_item = {"variable": variable}
        for field in ("lower", "upper"):
            value = item.get(field)
            try:
                parsed_item[field] = normalize_bound_expression(value, symbols)
            except Exception:
                parsed_item[field] = value
                errors.append(f"bounds[{index}].{field}")
        parsed_bounds.append(parsed_item)

    bound_variables = [item["variable"] for item in parsed_bounds]
    if len(bound_variables) != len(set(bound_variables)):
        errors.append("bounds.variables")
    if sorted(bound_variables) != sorted(variable_names):
        errors.append("bounds.variables")

    return parsed_bounds, list(dict.fromkeys(errors))


def normalize_bounds_structure(bounds):
    if isinstance(bounds, list):
        if not all(isinstance(item, dict) for item in bounds):
            return None
        return [dict(item) for item in bounds]

    if isinstance(bounds, dict):
        if {"variable", "lower", "upper"} <= set(bounds):
            return [dict(bounds)]

        normalized = []
        for variable, value in bounds.items():
            if isinstance(value, dict) and {"lower", "upper"} <= set(value):
                lower = value["lower"]
                upper = value["upper"]
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                lower, upper = value
            else:
                return None
            normalized.append(
                {"variable": str(variable), "lower": lower, "upper": upper}
            )
        return normalized

    return None


def normalize_bound_expression(value, symbols):
    if value is None:
        raise ValueError("bound is missing")
    text = str(value).strip()
    if not text:
        raise ValueError("bound is empty")
    if text in {"inf", "+inf"}:
        return "inf"
    if text == "-inf":
        return "-inf"
    return sp.sstr(parse_sympy_expression(text, symbols))


def parse_sympy_expression(value, symbols=None):
    if value is None:
        raise ValueError("expression is missing")
    return parse_expr(
        str(value),
        local_dict={**ALIASES, **(symbols or {})},
        transformations=TRANSFORMATIONS,
    )
