import sympy as sp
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


def parse_expression(value, symbols=None):
    local_dict = {**EXPRESSION_ALIASES, **(symbols or {})}
    return sp.sympify(value, locals=local_dict)




def parse_bound(value, symbols):
    if value == "-inf":
        return -sp.oo
    if value == "inf":
        return sp.oo
    return parse_expression(value, symbols)


def make_parameter_symbol(name, lower=None, upper=None):
    if str(lower) == "0":
        return sp.Symbol(name, real=True, nonnegative=True)
    return sp.Symbol(name, real=True)
