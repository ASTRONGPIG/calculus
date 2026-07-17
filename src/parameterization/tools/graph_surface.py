import sympy as sp

from .common import layer_result, parse_expression, sstr


def build_layer(args):
    dependent = args.get("dependent", "z")
    variables = args.get("variables") or ["x", "y"]
    parameters = args.get("parameters") or ["u", "v"]
    expression = args["expression"]
    bounds = args.get("bounds")

    if len(variables) != 2 or len(parameters) != 2:
        raise ValueError("graph_surface requires two variables and two parameters.")

    symbols = {name: sp.Symbol(name) for name in variables}
    parameter_symbols = {name: sp.Symbol(name) for name in parameters}
    expr = parse_expression(expression, symbols)
    expr = expr.subs({
        symbols[variables[0]]: parameter_symbols[parameters[0]],
        symbols[variables[1]]: parameter_symbols[parameters[1]],
    })

    if bounds is None:
        bounds = [
            {"variable": parameters[0], "lower": "-inf", "upper": "inf"},
            {"variable": parameters[1], "lower": "-inf", "upper": "inf"},
        ]

    components = {
        variables[0]: parameters[0],
        variables[1]: parameters[1],
        dependent: sstr(expr),
    }
    return layer_result(parameters, components, bounds)
