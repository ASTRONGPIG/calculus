import sympy as sp

from .sympy_utils import parse_model_expression


def simplify_integrand_with_bounds(integrand, integrals):
    """Safely simplify absolute values and square roots using integral bounds."""
    source = str(integrand)
    if "Abs(" not in source and "sqrt(" not in source:
        return source

    symbols = {
        item["variable"]: sp.Symbol(item["variable"], real=True)
        for item in integrals
        if item.get("variable")
    }
    expression = parse_model_expression(source, symbols)
    expression, symbols = _make_free_symbols_real(expression, symbols)
    if (
        not expression.has(sp.Abs)
        and not _has_extractable_square_root(expression)
        and not _has_double_angle_square_root(expression)
    ):
        return source

    assumptions = _build_bound_assumptions(integrals, symbols)
    rewritten = expression
    # The first pass can expose a new square root. For example,
    # sqrt(a**2*(1+cos(t))) first becomes Abs(a)*sqrt(1+cos(t)).
    for _ in range(2):
        rewritten = rewritten.replace(
            _is_double_angle_square_root,
            _rewrite_double_angle_square_root,
        )
        rewritten = rewritten.replace(
            _is_extractable_square_root,
            lambda node: _extract_square_root(node, assumptions),
        )
    refined = sp.refine(rewritten, assumptions)
    return sp.sstr(sp.factor_terms(refined))


def _make_free_symbols_real(expression, symbols):
    replacements = {}
    for symbol in expression.free_symbols:
        if symbol.is_real is True:
            symbols.setdefault(str(symbol), symbol)
            continue
        real_symbol = sp.Symbol(str(symbol), real=True)
        replacements[symbol] = real_symbol
        symbols[str(symbol)] = real_symbol
    return expression.xreplace(replacements), symbols


def _build_bound_assumptions(integrals, symbols):
    predicates = []

    # Bounds are stored inner-first. Read them outer-first so dependent bounds
    # can use facts already established for their outer variables.
    for item in reversed(integrals):
        variable = symbols.get(item.get("variable"))
        if variable is None:
            continue

        current = sp.And(*predicates) if predicates else sp.true
        lower = _parse_bound(item.get("lower"), symbols)
        upper = _parse_bound(item.get("upper"), symbols)

        if lower is not None and _ask_nonnegative(lower, current):
            predicates.append(sp.Q.nonnegative(variable))
        if upper is not None and _ask_nonpositive(upper, current):
            predicates.append(sp.Q.nonpositive(variable))

    return sp.And(*predicates) if predicates else sp.true


def _parse_bound(value, symbols):
    if value is None:
        return None
    try:
        return parse_model_expression(value, symbols)
    except (TypeError, ValueError, SyntaxError):
        return None


def _ask_nonnegative(expression, assumptions):
    if expression.is_nonnegative is True:
        return True
    return sp.ask(sp.Q.nonnegative(expression), assumptions) is True


def _ask_nonpositive(expression, assumptions):
    if expression.is_nonpositive is True:
        return True
    return sp.ask(sp.Q.nonpositive(expression), assumptions) is True


def _has_extractable_square_root(expression):
    return any(_is_extractable_square_root(node) for node in sp.preorder_traversal(expression))


def _has_double_angle_square_root(expression):
    return any(_is_double_angle_square_root(node) for node in sp.preorder_traversal(expression))


def _is_double_angle_square_root(node):
    return _double_angle_replacement(node) is not None


def _rewrite_double_angle_square_root(node):
    replacement = _double_angle_replacement(node)
    return replacement if replacement is not None else node


def _double_angle_replacement(node):
    if not isinstance(node, sp.Pow) or node.exp != sp.S.Half:
        return None

    base = sp.expand_mul(node.base)
    for function in base.atoms(sp.cos, sp.cosh):
        argument = function.args[0]
        if argument.is_real is not True:
            continue

        coefficient = base.coeff(function)
        if coefficient == 0:
            continue
        remainder = sp.simplify(base - coefficient * function)
        half_argument = argument / 2

        if function.func == sp.cos and sp.simplify(remainder - coefficient) == 0:
            return sp.sqrt(2 * coefficient * sp.cos(half_argument) ** 2)
        if function.func == sp.cos and sp.simplify(remainder + coefficient) == 0:
            return sp.sqrt(-2 * coefficient * sp.sin(half_argument) ** 2)
        if function.func == sp.cosh and sp.simplify(remainder - coefficient) == 0:
            return sp.sqrt(2 * coefficient * sp.cosh(half_argument) ** 2)
        if function.func == sp.cosh and sp.simplify(remainder + coefficient) == 0:
            return sp.sqrt(2 * coefficient * sp.sinh(half_argument) ** 2)

    return None


def _is_extractable_square_root(node):
    if not isinstance(node, sp.Pow) or node.exp != sp.S.Half:
        return False
    return any(
        exponent.is_Integer and int(exponent) % 2 == 0 and exponent != 0
        for exponent in sp.factor(node.base).as_powers_dict().values()
    )


def _extract_square_root(node, assumptions):
    factored = sp.factor(node.base)
    outside = sp.S.One
    remainder = sp.S.One
    extracted = False

    for factor, exponent in factored.as_powers_dict().items():
        if exponent.is_Integer and int(exponent) % 2 == 0 and exponent != 0:
            outside *= factor ** (int(exponent) // 2)
            extracted = True
        else:
            remainder *= factor**exponent

    if not extracted:
        return node

    # Pulling out an even power introduces an absolute value over the real
    # domain. refine() removes it only when the bounds prove its sign.
    candidate = sp.Abs(outside) * sp.sqrt(remainder)
    candidate = sp.refine(candidate, assumptions)
    if sp.simplify(candidate**2 - node.base) != 0:
        return node
    return candidate
