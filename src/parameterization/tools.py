import sympy as sp


def apply_parameterization_tool(data):
    tool = data.get("parameterization_tool")
    if not tool:
        return data

    name = tool.get("name")
    args = tool.get("args") or {}
    if name == "line_segment":
        return _line_segment(data, args)
    if name == "circle_curve":
        return _circle_curve(data, args)
    if name == "graph_surface_unit_disk":
        return _graph_surface_unit_disk(data, args)
    if name == "sphere_surface":
        return _sphere_surface(data, args)

    raise ValueError(f"Unknown parameterization tool: {name}")


def _line_segment(data, args):
    start = args["start"]
    end = args["end"]
    parameter = args.get("parameter", "t")
    coordinates = ["x", "y", "z"][:len(start)]

    components = {}
    for coordinate, start_value, end_value in zip(coordinates, start, end):
        components[coordinate] = _sstr(
            _sympify(start_value) + sp.Symbol(parameter) * (_sympify(end_value) - _sympify(start_value))
        )

    data["strategy"] = "line_segment"
    data["curve"] = {
        "parameter": parameter,
        "components": components,
        "lower": "0",
        "upper": "1",
    }
    return data


def _circle_curve(data, args):
    radius = _sympify(args.get("radius", "1"))
    parameter = args.get("parameter", "t")
    lower = args.get("lower", "0")
    upper = args.get("upper", "2*pi")
    t = sp.Symbol(parameter)

    data["strategy"] = "circle"
    data["curve"] = {
        "parameter": parameter,
        "components": {
            "x": _sstr(radius * sp.cos(t)),
            "y": _sstr(radius * sp.sin(t)),
        },
        "lower": lower,
        "upper": upper,
    }
    return data


def _graph_surface_unit_disk(data, args):
    z_expression = args["z"]
    radius = _sympify(args.get("radius", "1"))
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

    data["strategy"] = "polar_graph_surface"
    data["surface"] = {
        "components": {
            "x": _sstr(r * sp.cos(theta)),
            "y": _sstr(r * sp.sin(theta)),
            "z": _sstr(z_polar),
        },
        "parameters": [
            {"variable": r_name, "lower": "0", "upper": _sstr(radius)},
            {"variable": theta_name, "lower": "0", "upper": "2*pi"},
        ],
    }
    return data


def _sphere_surface(data, args):
    radius = _sympify(args.get("radius", "1"))
    phi_name = args.get("polar_parameter", "phi")
    theta_name = args.get("angle_parameter", "theta")
    part = args.get("part", "full")
    phi = sp.Symbol(phi_name)
    theta = sp.Symbol(theta_name)
    phi_upper = "pi/2" if part == "upper" else "pi"

    data["strategy"] = "sphere"
    data["surface"] = {
        "components": {
            "x": _sstr(radius * sp.sin(phi) * sp.cos(theta)),
            "y": _sstr(radius * sp.sin(phi) * sp.sin(theta)),
            "z": _sstr(radius * sp.cos(phi)),
        },
        "parameters": [
            {"variable": phi_name, "lower": "0", "upper": phi_upper},
            {"variable": theta_name, "lower": "0", "upper": "2*pi"},
        ],
    }
    return data


def _sympify(value):
    return sp.sympify(value)


def _sstr(value):
    return sp.sstr(sp.simplify(value))
