import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


EXPRESSION_ALIASES = {
    "arccos": sp.acos,
    "arcsin": sp.asin,
    "arctan": sp.atan,
    "arccosh": sp.acosh,
    "arcsinh": sp.asinh,
    "arctanh": sp.atanh,
    "ln": sp.log,
    "e": sp.E,
}

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def parse_model_expression(value, symbols=None):
    local_dict = {**EXPRESSION_ALIASES, **(symbols or {})}
    return parse_expr(
        str(value),
        local_dict=local_dict,
        transformations=TRANSFORMATIONS,
    )


def sstr(value):
    return sp.sstr(sp.simplify(value))
