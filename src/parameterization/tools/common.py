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


def layer_result(parameters, components, bounds):
    return {
        "dimension": len(parameters),
        "coordinate_count": len(components),
        "parameterization": {
            "parameters": list(parameters),
            "components": dict(components),
            "bounds": list(bounds),
        },
    }


def parse_expression(value, symbols=None):
    return parse_expr(
        str(value),
        local_dict=symbols or {},
        transformations=TRANSFORMATIONS,
    )


def sympify_value(value):
    return parse_expression(value)


def sstr(value):
    return sp.sstr(sp.simplify(value))
