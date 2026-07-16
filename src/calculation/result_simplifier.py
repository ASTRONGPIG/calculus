import sympy as sp


def simplify_result(result):
    """Return a compact, readable form of a fully evaluated result."""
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
    """Use familiar logarithms without rewriting inverse trigonometric functions."""
    inverse_hyperbolic = {sp.asinh, sp.acosh, sp.atanh}
    return expression.replace(
        lambda node: node.func in inverse_hyperbolic,
        lambda node: node.rewrite(sp.log),
    )


def _ensure_fully_evaluated(expression):
    if expression.has(sp.Integral):
        raise ValueError("SymPy could not fully evaluate this integral.")
