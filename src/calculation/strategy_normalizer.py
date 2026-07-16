from copy import deepcopy

import sympy as sp

from ..parameterization.tools import apply_parameterization_tool


def normalize_strategy(data):
    data = deepcopy(data)
    data = apply_parameterization_tool(data)
    if data.get("type") == "surface_integral_scalar":
        return _normalize_surface_integral(data)
    return data


def _normalize_surface_integral(data):
    normalized = _graph_unit_disk_to_polar(data)
    if normalized is not None:
        return normalized
    return data


def _graph_unit_disk_to_polar(data):
    surface = data.get("surface") or {}
    components = surface.get("components") or {}
    parameters = surface.get("parameters") or []
    if len(parameters) != 2:
        return None

    parameter_symbols = {
        item["variable"]: sp.Symbol(item["variable"])
        for item in parameters
    }
    coordinate_symbols = {
        coordinate: sp.Symbol(coordinate)
        for coordinate in components
    }
    symbols = {**parameter_symbols, **coordinate_symbols}

    component_exprs = {
        coordinate: sp.sympify(component, locals=symbols)
        for coordinate, component in components.items()
    }
    x_component = component_exprs.get("x")
    y_component = component_exprs.get("y")
    z_component = component_exprs.get("z")
    if z_component is None:
        return None

    parameter_set = set(parameter_symbols.values())
    if {x_component, y_component} != parameter_set:
        return None
    if not _looks_like_unit_disk_bounds(parameters, symbols):
        return None

    x_symbol = coordinate_symbols.get("x", sp.Symbol("x"))
    y_symbol = coordinate_symbols.get("y", sp.Symbol("y"))
    x_param = x_component
    y_param = y_component
    z_as_xy = z_component.subs({
        x_param: x_symbol,
        y_param: y_symbol,
    })

    r = sp.Symbol("r")
    theta = sp.Symbol("theta")
    z_polar = sp.simplify(
        z_as_xy.subs({
            x_symbol: r * sp.cos(theta),
            y_symbol: r * sp.sin(theta),
        })
    )

    normalized = deepcopy(data)
    normalized["strategy"] = "polar_graph_surface"
    normalized["surface"] = {
        "components": {
            "x": "r*cos(theta)",
            "y": "r*sin(theta)",
            "z": sp.sstr(z_polar),
        },
        "parameters": [
            {"variable": "r", "lower": "0", "upper": "1"},
            {"variable": "theta", "lower": "0", "upper": "2*pi"},
        ],
    }
    return normalized


def _looks_like_unit_disk_bounds(parameters, symbols):
    bounds = [
        (
            sp.sympify(item["lower"], locals=symbols),
            sp.sympify(item["upper"], locals=symbols),
        )
        for item in parameters
    ]

    for index, (lower, upper) in enumerate(bounds):
        other_var = sp.Symbol(parameters[1 - index]["variable"])
        disk_lower = -sp.sqrt(1 - other_var ** 2)
        disk_upper = sp.sqrt(1 - other_var ** 2)
        if (
            sp.simplify(lower - disk_lower) == 0
            and sp.simplify(upper - disk_upper) == 0
        ):
            other_lower, other_upper = bounds[1 - index]
            if (
                sp.simplify(other_lower + 1) == 0
                and sp.simplify(other_upper - 1) == 0
            ):
                return True

    return False
