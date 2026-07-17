import sympy as sp

from .common import layer_result, sstr, sympify_value


def build_layer(args):
    start = args["start"]
    end = args["end"]
    parameter = args.get("parameter", "t")
    coordinates = ["x", "y", "z"][:len(start)]

    components = {}
    for coordinate, start_value, end_value in zip(coordinates, start, end):
        components[coordinate] = sstr(
            sympify_value(start_value)
            + sp.Symbol(parameter) * (sympify_value(end_value) - sympify_value(start_value))
        )

    return layer_result(
        [parameter],
        components,
        [{"variable": parameter, "lower": "0", "upper": "1"}],
    )
