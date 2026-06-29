import sympy as sp

from ..sympy_utils import make_parameter_symbol, parse_bound, simplify_result


def solve_surface_integral_scalar(data):
    surface = data["surface"]
    parameters = surface["parameters"]
    if len(parameters) != 2:
        raise ValueError("A scalar surface integral requires exactly two parameters.")

    parameter_symbols = {
        item["variable"]: make_parameter_symbol(
            item["variable"],
            item.get("lower"),
            item.get("upper"),
        )
        for item in parameters
    }
    symbols = dict(parameter_symbols)
    symbols.update({
        coordinate: sp.Symbol(coordinate)
        for coordinate in surface["components"]
    })

    component_values = {
        coordinate: sp.sympify(component, locals=symbols)
        for coordinate, component in surface["components"].items()
    }
    expr = sp.sympify(data["integrand"], locals=symbols)
    substitutions = {
        symbols[coordinate]: component
        for coordinate, component in component_values.items()
    }

    first_parameter = parameter_symbols[parameters[0]["variable"]]
    second_parameter = parameter_symbols[parameters[1]["variable"]]
    position = sp.Matrix([
        component_values.get("x", 0),
        component_values.get("y", 0),
        component_values.get("z", 0),
    ])
    normal_magnitude = position.diff(first_parameter).cross(
        position.diff(second_parameter)
    ).norm()
    normal_magnitude = sp.simplify(sp.trigsimp(normal_magnitude))

    integrand = sp.simplify(sp.trigsimp(expr.subs(substitutions) * normal_magnitude))
    limits = []
    for item in parameters:
        variable = parameter_symbols[item["variable"]]
        limits.append(
            (
                variable,
                parse_bound(item["lower"], symbols),
                parse_bound(item["upper"], symbols),
            )
        )

    return simplify_result(sp.integrate(integrand, *limits))
