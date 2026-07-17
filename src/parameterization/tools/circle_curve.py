import sympy as sp

from .common import layer_result, sstr, sympify_value


def build_layer(args):
    radius = sympify_value(args.get("radius", "1"))
    parameter = args.get("parameter", "t")
    lower = args.get("lower", "0")
    upper = args.get("upper", "2*pi")
    t = sp.Symbol(parameter)

    return layer_result(
        [parameter],
        {
            "x": sstr(radius * sp.cos(t)),
            "y": sstr(radius * sp.sin(t)),
        },
        [{"variable": parameter, "lower": lower, "upper": upper}],
    )
