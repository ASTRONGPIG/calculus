import sympy as sp

from .sympy_utils import parse_model_expression, sstr


def gram_factor(parameterization):
    parameters = [sp.Symbol(name) for name in parameterization["parameters"]]
    components = [
        parse_model_expression(expression, _parameter_symbols(parameterization))
        for expression in parameterization["components"].values()
    ]
    position = sp.Matrix(components)
    jacobian = position.jacobian(parameters)
    gram_matrix = jacobian.T * jacobian
    return sp.sqrt(sp.simplify(gram_matrix.det()))


def substitute_integrand(integrand, parameterization):
    parameter_symbols = _parameter_symbols(parameterization)
    coordinate_symbols = {
        coordinate: sp.Symbol(coordinate)
        for coordinate in parameterization["components"]
    }
    symbols = {**coordinate_symbols, **parameter_symbols}
    expression = parse_model_expression(integrand, symbols)
    substitutions = {
        coordinate_symbols[coordinate]: parse_model_expression(component, parameter_symbols)
        for coordinate, component in parameterization["components"].items()
    }
    return expression.subs(substitutions)


def gram_integrand(integrand, parameterization):
    expression = substitute_integrand(integrand, parameterization)
    factor = gram_factor(parameterization)
    return sstr(sp.simplify(expression * factor))


def _parameter_symbols(parameterization):
    return {
        name: sp.Symbol(name)
        for name in parameterization["parameters"]
    }
