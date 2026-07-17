import sympy as sp

from .common import layer_result, sstr, sympify_value


def build_layer(args):
    radius = sympify_value(args.get("radius", "1"))
    phi_name = args.get("polar_parameter", "phi")
    theta_name = args.get("angle_parameter", "theta")
    part = args.get("part", "full")
    phi = sp.Symbol(phi_name)
    theta = sp.Symbol(theta_name)
    phi_upper = "pi/2" if part == "upper" else "pi"

    return layer_result(
        [phi_name, theta_name],
        {
            "x": sstr(radius * sp.sin(phi) * sp.cos(theta)),
            "y": sstr(radius * sp.sin(phi) * sp.sin(theta)),
            "z": sstr(radius * sp.cos(phi)),
        },
        [
            {"variable": phi_name, "lower": "0", "upper": phi_upper},
            {"variable": theta_name, "lower": "0", "upper": "2*pi"},
        ],
    )
