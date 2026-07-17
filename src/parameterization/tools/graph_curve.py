import sympy as sp

from .common import layer_result, parse_expression, sstr


def build_layer(args):
    independent = args.get("independent", "x")
    dependent = args.get("dependent", "y")
    expression = args["expression"]
    parameter = args.get("parameter", "t")
    lower = args.get("lower", "-inf")
    upper = args.get("upper", "inf")

    t = sp.Symbol(parameter)
    base_symbol = sp.Symbol(independent)
    expr = parse_expression(expression, {independent: base_symbol}).subs(base_symbol, t)
    components = {
        independent: parameter,
        dependent: sstr(expr),
    }
    return layer_result(
        [parameter],
        components,
        [{"variable": parameter, "lower": lower, "upper": upper}],
    )
