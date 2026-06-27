import json

import sympy as sp


class IntegralSolver:
    def solve(self, parsed):
        data = json.loads(parsed)
        x = sp.Symbol(data["variable"])
        expr = sp.sympify(data["integrand"])

        if data["type"] == "indefinite_integral":
            return sp.integrate(expr, x)

        lower = self._parse_bound(data["lower"])
        upper = self._parse_bound(data["upper"])

        return sp.integrate(expr, (x, lower, upper))

    @staticmethod
    def _parse_bound(value):
        if value is None:
            return None
        if value == "-inf":
            return -sp.oo
        if value == "inf":
            return sp.oo
        return sp.sympify(value)
