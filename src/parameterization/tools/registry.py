from .circle_curve import build_layer as build_circle_curve_layer
from .graph_curve import build_layer as build_graph_curve_layer
from .graph_surface import build_layer as build_graph_surface_layer
from .graph_surface_unit_disk import build_layer as build_graph_surface_unit_disk_layer
from .line_segment import build_layer as build_line_segment_layer
from .rational_y_tx import build_layer as build_rational_y_tx_layer
from .sphere_surface import build_layer as build_sphere_surface_layer


LAYER_TOOLS = {
    "line_segment": build_line_segment_layer,
    "rational_y_tx": build_rational_y_tx_layer,
    "circle_curve": build_circle_curve_layer,
    "graph_curve": build_graph_curve_layer,
    "graph_surface": build_graph_surface_layer,
    "graph_surface_unit_disk": build_graph_surface_unit_disk_layer,
    "sphere_surface": build_sphere_surface_layer,
}


def is_registered_parameterization_tool(name):
    return str(name or "").strip() in LAYER_TOOLS


def apply_layer_parameterization_tool(tool_call):
    name = tool_call.get("name")
    args = tool_call.get("args") or {}
    builder = LAYER_TOOLS.get(name)
    if builder is None:
        raise ValueError(f"Unknown parameterization tool: {name}")
    return builder(args)


def apply_parameterization_tool(data):
    tool = data.get("parameterization_tool")
    if not tool:
        return data

    name = tool.get("name")
    args = tool.get("args") or {}
    builder = LAYER_TOOLS.get(name)
    if builder is None:
        raise ValueError(f"Unknown parameterization tool: {name}")
    return {**data, **builder(args)}


def build_modeling_problem(problem, parameterization):
    details = _format_parameterization(parameterization)
    if not details:
        return problem
    return f"{problem} Use parameterization {details}."


def _format_parameterization(parameterization):
    if not parameterization:
        return ""
    components = parameterization.get("components") or {}
    bounds = parameterization.get("bounds") or []
    component_text = ", ".join(
        f"{coordinate}={value}" for coordinate, value in components.items()
    )
    bound_text = ", ".join(
        f"{item['lower']} <= {item['variable']} <= {item['upper']}"
        for item in bounds
    )
    if bound_text:
        return f"{component_text}; {bound_text}"
    return component_text
