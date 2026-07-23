import sympy as sp

from .common import layer_result, parse_expression, sstr


def build_layer(args):
    x_coordinate = args.get("x_coordinate", "x")
    y_coordinate = args.get("y_coordinate", "y")
    parameter_name = args.get("parameter", "t")
    lower = args.get("lower", "0")
    upper = args.get("upper", "inf")
    boundary_x = args["boundary_x"]

    parameter = sp.Symbol(parameter_name)
    x_boundary = parse_expression(
        boundary_x,
        {parameter_name: parameter},
    )
    y_boundary = sp.simplify(parameter * x_boundary)

    if not args.get("fill_region", False):
        return layer_result(
            [parameter_name],
            {
                x_coordinate: sstr(x_boundary),
                y_coordinate: sstr(y_boundary),
            },
            [{"variable": parameter_name, "lower": lower, "upper": upper}],
        )

    scale_name = args.get("scale_parameter", "s")
    if scale_name == parameter_name:
        raise ValueError("scale_parameter must differ from parameter.")
    scale = sp.Symbol(scale_name)
    return layer_result(
        [scale_name, parameter_name],
        {
            x_coordinate: sstr(scale * x_boundary),
            y_coordinate: sstr(scale * y_boundary),
        },
        [
            {"variable": scale_name, "lower": "0", "upper": "1"},
            {"variable": parameter_name, "lower": lower, "upper": upper},
        ],
    )
