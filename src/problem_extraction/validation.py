import re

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
    "acos": sp.acos,
    "acosh": sp.acosh,
    "arccos": sp.acos,
    "arccosh": sp.acosh,
    "arcsin": sp.asin,
    "arcsinh": sp.asinh,
    "arctan": sp.atan,
    "arctanh": sp.atanh,
    "asin": sp.asin,
    "asinh": sp.asinh,
    "atan": sp.atan,
    "atanh": sp.atanh,
    "e": sp.E,
    "inf": sp.oo,
    "ln": sp.log,
}

MATH_ONLY_COMMANDS = {
    "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda",
    "mu", "pi", "rho", "sigma", "phi", "omega",
    "int", "iint", "iiint", "oint", "sum", "prod", "lim",
    "frac", "dfrac", "tfrac", "sqrt", "partial", "nabla",
    "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp",
    "infty", "le", "leq", "ge", "geq", "neq", "approx",
    "cdot", "times", "pm", "mp", "to", "mapsto",
}

DANGEROUS_TEX_COMMANDS = {
    "catcode", "csname", "def", "documentclass", "include", "input",
    "immediate", "newcommand", "openin", "openout", "read",
    "renewcommand", "usepackage", "write", "write18",
}

TEX_COMMAND_RE = re.compile(r"\\([A-Za-z]+[0-9]*)")


def validate_problem_tex(problem):
    text = str(problem or "")
    errors = []
    in_math = False
    index = 0

    while index < len(text):
        if text.startswith(r"\(", index):
            if in_math:
                errors.append("problem.unbalanced_math_delimiters")
            in_math = True
            index += 2
            continue
        if text.startswith(r"\)", index):
            if not in_math:
                errors.append("problem.unbalanced_math_delimiters")
            in_math = False
            index += 2
            continue
        if text.startswith(r"\[", index) or text.startswith(r"\]", index):
            errors.append("problem.forbidden_math_delimiter")
            index += 2
            continue

        char = text[index]
        if char == "$" and not _is_escaped(text, index):
            errors.append("problem.forbidden_math_delimiter")
        elif not in_math and char in {"^", "_"} and not _is_escaped(text, index):
            errors.append("problem.math_outside_math_mode")
        elif char == "\\":
            match = TEX_COMMAND_RE.match(text, index)
            if match:
                command = match.group(1)
                if command in DANGEROUS_TEX_COMMANDS:
                    errors.append("problem.forbidden_tex_command")
                elif not in_math and command in MATH_ONLY_COMMANDS:
                    errors.append("problem.math_outside_math_mode")
                index = match.end()
                continue
        index += 1

    if in_math:
        errors.append("problem.unbalanced_math_delimiters")
    return list(dict.fromkeys(errors))


def _is_escaped(text, index):
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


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
