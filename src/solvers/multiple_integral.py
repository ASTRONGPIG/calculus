import sympy as sp

from ..sympy_utils import parse_bound, simplify_result


def solve_multiple_integral(data):
    data = normalize_integral_data(data)
    integrals = data["integrals"]
    symbols = {
        item["variable"]: sp.Symbol(item["variable"])
        for item in integrals
    }
    expr = sp.sympify(data["integrand"], locals=symbols)

    limits = []
    for item in integrals:
        variable = symbols[item["variable"]]
        lower = item.get("lower")
        upper = item.get("upper")

        if lower is None and upper is None:
            limits.append(variable)
        elif lower is not None and upper is not None:
            limits.append(
                (
                    variable,
                    parse_bound(lower, symbols),
                    parse_bound(upper, symbols),
                )
            )
        else:
            raise ValueError(
                f"Integral for {item['variable']} must have both bounds or no bounds."
            )

    return simplify_result(sp.integrate(expr, *limits))


def normalize_integral_data(data):
    if "integrals" in data:
        return data

    integral = {
        "variable": data["variable"],
        "lower": None,
        "upper": None,
    }
    if data.get("type") == "definite_integral":
        integral["lower"] = data["lower"]
        integral["upper"] = data["upper"]

    return {
        "integrand": data["integrand"],
        "integrals": [integral],
    }
