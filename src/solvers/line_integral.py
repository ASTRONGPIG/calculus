import sympy as sp

from ..sympy_utils import make_parameter_symbol, parse_bound, simplify_result


def solve_line_integral_scalar(data):
    curve = data["curve"]
    parameter_name = curve["parameter"]
    parameter = make_parameter_symbol(
        parameter_name,
        curve.get("lower"),
        curve.get("upper"),
    )
    symbols = {parameter_name: parameter}
    symbols.update({
        coordinate: sp.Symbol(coordinate)
        for coordinate in curve["components"]
    })

    components = [
        sp.sympify(component, locals=symbols)
        for component in curve["components"].values()
    ]
    expr = sp.sympify(data["integrand"], locals=symbols)
    substitutions = {
        symbols[coordinate]: sp.sympify(component, locals=symbols)
        for coordinate, component in curve["components"].items()
    }

    speed = sp.sqrt(
        sum(sp.diff(component, parameter) ** 2 for component in components)
    )
    speed = sp.simplify(sp.trigsimp(speed))
    integrand = sp.simplify(sp.trigsimp(expr.subs(substitutions) * speed))
    lower = parse_bound(curve["lower"], symbols)
    upper = parse_bound(curve["upper"], symbols)

    return simplify_result(sp.integrate(integrand, (parameter, lower, upper)))
