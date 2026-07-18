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


def validate_parameterization_result(result):
    missing = list(result.get("missing_fields") or [])
    if (
        result.get("method") == "unsupported"
        or result.get("type") == "unsupported"
        or result.get("dimension") == "unsupported"
    ):
        missing.append("parameterization")

    normalized, validation_errors = validate_parameterization(
        result.get("parameterization")
    )
    missing.extend(validation_errors)

    parameters = normalized.get("parameters") if normalized else []
    components = normalized.get("components") if normalized else {}
    if parameters and result.get("dimension") not in {None, ""}:
        try:
            if int(result["dimension"]) != len(parameters):
                missing.append("dimension")
        except (TypeError, ValueError):
            missing.append("dimension")
    if components and result.get("coordinate_count") not in {None, ""}:
        try:
            if int(result["coordinate_count"]) != len(components):
                missing.append("coordinate_count")
        except (TypeError, ValueError):
            missing.append("coordinate_count")

    return normalized, list(dict.fromkeys(missing))


def validate_parameterization(parameterization):
    normalized = normalize_parameterization(parameterization)
    if not normalized:
        return normalized, ["parameterization"]

    errors = []
    parameters = normalized.get("parameters")
    components = normalized.get("components")
    bounds = normalized.get("bounds")

    if not isinstance(parameters, list) or not parameters:
        errors.append("parameters")
        parameters = []
    else:
        parameters = [str(name) for name in parameters]
        normalized["parameters"] = parameters

    symbols = {name: sp.Symbol(name) for name in parameters}

    if not isinstance(components, dict) or not components:
        errors.append("components")
    else:
        parsed_components = {}
        for coordinate, value in components.items():
            try:
                expression = parse_sympy_expression(value, symbols)
                if not isinstance(expression, sp.Expr):
                    raise ValueError("component is not a scalar expression")
                parsed_components[str(coordinate)] = sp.sstr(expression)
            except Exception:
                parsed_components[str(coordinate)] = value
                errors.append(f"components.{coordinate}")
        normalized["components"] = parsed_components

    if not isinstance(bounds, list) or not bounds:
        errors.append("bounds")
    else:
        parsed_bounds = []
        for index, item in enumerate(bounds):
            if not isinstance(item, dict):
                errors.append(f"bounds[{index}].structure")
                continue
            variable = str(item.get("variable") or "")
            if not variable:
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
        normalized["bounds"] = parsed_bounds

        bound_variables = [item["variable"] for item in parsed_bounds]
        if sorted(bound_variables) != sorted(parameters):
            errors.append("bounds.variables")

    return normalized, list(dict.fromkeys(errors))


def normalize_parameterization(parameterization):
    if not isinstance(parameterization, dict):
        return parameterization
    return {
        key: parameterization[key]
        for key in ("parameters", "components", "bounds")
        if key in parameterization
    }


def missing_parameterization_fields(result):
    _, errors = validate_parameterization_result(result)
    return errors


def missing_parameterization_detail_fields(parameterization):
    _, errors = validate_parameterization(parameterization)
    return errors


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
