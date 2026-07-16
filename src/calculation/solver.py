import multiprocessing as mp
import traceback

from ..common import load_json_from_llm
from .line_integral import solve_line_integral_scalar
from .multiple_integral import solve_multiple_integral
from .result_simplifier import simplify_result
from .surface_integral import solve_surface_integral_scalar
from .strategy_normalizer import normalize_strategy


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
        data = normalize_strategy(data)

        integral_type = data.get("type", "multiple_integral")
        if integral_type == "line_integral_scalar":
            return simplify_result(solve_line_integral_scalar(data))
        if integral_type == "surface_integral_scalar":
            return simplify_result(solve_surface_integral_scalar(data))
        if integral_type in {"multiple_integral", "definite_integral", "indefinite_integral"}:
            return simplify_result(solve_multiple_integral(data))

        raise ValueError(f"Unsupported integral type: {integral_type}")

    @staticmethod
    def _validate_model(data):
        if data.get("type") == "unsupported":
            reason = "; ".join(data.get("missing_info") or ["unsupported problem"])
            raise ValueError(f"Unsupported problem: {reason}")

        confidence = data.get("confidence")
        if confidence is not None and float(confidence) < 0.6:
            raise ValueError(f"Low confidence model: {confidence}")

        missing_info = data.get("missing_info") or []
        if missing_info:
            raise ValueError("Missing information: " + "; ".join(map(str, missing_info)))
