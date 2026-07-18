def format_parameterization_report(parameterized):
    parameterization = parameterized.get("parameterization") or {}
    lines = [
        f"Method: {parameterized.get('method')}",
        f"Tool: {parameterized.get('tool') or '<none>'}",
        f"Manifold dimension: {parameterized.get('dimension')}",
        f"Coordinate count: {parameterized.get('coordinate_count')}",
        "Components:",
    ]

    components = parameterization.get("components") or {}
    if components:
        for coordinate, expression in components.items():
            lines.append(f"  {coordinate} = {expression}")
    else:
        lines.append("  <missing>")

    lines.append("Bounds:")
    bounds = parameterization.get("bounds") or []
    if bounds:
        for item in bounds:
            variable = item.get("variable", "?")
            lower = item.get("lower", "?")
            upper = item.get("upper", "?")
            lines.append(f"  {lower} <= {variable} <= {upper}")
    else:
        lines.append("  <missing>")

    if parameterized.get("error"):
        error_type = parameterized.get("error_type") or "Error"
        lines.append(f"Error: {error_type}: {parameterized['error']}")

    return "\n".join(lines)
