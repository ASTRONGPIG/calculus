import multiprocessing as mp
import traceback

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..common import load_json_from_llm


EXPRESSION_ALIASES = {
    "arccos": sp.acos,
    "arcsin": sp.asin,
    "arctan": sp.atan,
    "arccosh": sp.acosh,
    "arcsinh": sp.asinh,
    "arctanh": sp.atanh,
    "ln": sp.log,
    "e": sp.E,
}

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _solve_worker(parsed, queue):
    try:
        result = IntegralSolver(timeout_seconds=None).solve(parsed)
        queue.put(("ok", result))
    except Exception as exc:
        queue.put(("error", type(exc).__name__, str(exc), traceback.format_exc()))


class IntegralSolver:
    def __init__(self, timeout_seconds=90):
        self.timeout_seconds = timeout_seconds

    def solve(self, parsed):
        if self.timeout_seconds is not None:
            return self._solve_with_timeout(parsed)
        return self._solve(parsed)

    def _solve_with_timeout(self, parsed):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        process = ctx.Process(target=_solve_worker, args=(parsed, queue))
        process.start()
        process.join(self.timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join()
            raise TimeoutError("timeout")

        if queue.empty():
            raise RuntimeError("SymPy worker exited without returning a result.")

        status, *payload = queue.get()
        if status == "ok":
            return payload[0]

        error_type, message, _traceback_text = payload
        if error_type == "TimeoutError":
            raise TimeoutError(message)
        raise ValueError(message)

    def _solve(self, parsed):
        data = load_json_from_llm(parsed)
        self._validate_model(data)
        return simplify_result(solve_multiple_integral(data))

    @staticmethod
    def _validate_model(data):
        integral_type = data.get("type")
        if integral_type == "unsupported":
            reason = "; ".join(data.get("missing_info") or ["unsupported problem"])
            raise ValueError(f"Unsupported problem: {reason}")
        if integral_type != "multiple_integral":
            raise ValueError(f"Unsupported calculation input type: {integral_type}")

        confidence = data.get("confidence")
        if confidence is not None and float(confidence) < 0.6:
            raise ValueError(f"Low confidence model: {confidence}")

        missing_info = data.get("missing_info") or []
        if missing_info:
            raise ValueError("Missing information: " + "; ".join(map(str, missing_info)))

        if not data.get("integrand"):
            raise ValueError("Missing information: integrand")
        if not data.get("integrals"):
            raise ValueError("Missing information: integrals")


def solve_multiple_integral(data):
    integrals = data["integrals"]
    symbols = {
        item["variable"]: sp.Symbol(item["variable"])
        for item in integrals
    }
    expr = parse_expression(data["integrand"], symbols)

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

    return sp.integrate(expr, *limits)


def parse_expression(value, symbols=None):
    local_dict = {**EXPRESSION_ALIASES, **(symbols or {})}
    return parse_expr(
        str(value),
        local_dict=local_dict,
        transformations=TRANSFORMATIONS,
    )


def parse_bound(value, symbols):
    if value == "-inf":
        return -sp.oo
    if value == "inf":
        return sp.oo
    return parse_expression(value, symbols)


def simplify_result(result):
    evaluated = sp.sympify(result).doit()
    _ensure_fully_evaluated(evaluated)

    candidates = _build_candidates(evaluated)
    simplified = min(candidates, key=_complexity_score)
    simplified = _rewrite_inverse_hyperbolic(simplified)
    simplified = sp.factor_terms(simplified)

    _ensure_fully_evaluated(simplified)
    return simplified


def _build_candidates(expression):
    candidates = [expression]
    simplified = _try_transform(sp.simplify, expression)
    candidates.extend([simplified, _try_transform(sp.trigsimp, simplified)])

    for candidate in tuple(candidates):
        candidates.extend(
            [
                _try_transform(sp.factor_terms, candidate),
                _try_transform(sp.together, candidate),
                _try_transform(sp.cancel, candidate),
                _try_transform(sp.radsimp, candidate),
                _try_transform(sp.powsimp, candidate),
                _collect_functions(candidate),
            ]
        )

    return list(dict.fromkeys(candidates))


def _collect_functions(expression):
    functions = sorted(expression.atoms(sp.Function), key=sp.default_sort_key)
    if not functions:
        return expression
    return _try_transform(lambda value: sp.collect(value, functions), expression)


def _try_transform(transform, expression):
    try:
        return transform(expression)
    except (NotImplementedError, TypeError, ValueError, ZeroDivisionError):
        return expression


def _complexity_score(expression):
    operation_count = int(sp.count_ops(expression, visual=False))
    text_length = len(sp.sstr(expression))
    return operation_count, text_length


def _rewrite_inverse_hyperbolic(expression):
    inverse_hyperbolic = {sp.asinh, sp.acosh, sp.atanh}
    return expression.replace(
        lambda node: node.func in inverse_hyperbolic,
        lambda node: node.rewrite(sp.log),
    )


def _ensure_fully_evaluated(expression):
    if expression.has(sp.Integral):
        raise ValueError("SymPy could not fully evaluate this integral.")
