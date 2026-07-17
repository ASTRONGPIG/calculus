import sympy as sp

from .common import layer_result, sstr, sympify_value


def build_layer(args):
    z_expression = args["z"]
    radius = sympify_value(args.get("radius", "1"))
    r_name = args.get("radial_parameter", "r")
    theta_name = args.get("angle_parameter", "theta")

    x, y = sp.symbols("x y")
    r = sp.Symbol(r_name)
    theta = sp.Symbol(theta_name)
    z = sp.sympify(z_expression, locals={"x": x, "y": y})
    z_polar = sp.simplify(z.subs({
        x: r * sp.cos(theta),
        y: r * sp.sin(theta),
    }))

    return layer_result(
        [r_name, theta_name],
        {
            "x": sstr(r * sp.cos(theta)),
            "y": sstr(r * sp.sin(theta)),
            "z": sstr(z_polar),
        },
        [
            {"variable": r_name, "lower": "0", "upper": sstr(radius)},
            {"variable": theta_name, "lower": "0", "upper": "2*pi"},
        ],
    )
