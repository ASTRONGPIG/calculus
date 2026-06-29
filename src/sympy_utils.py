import sympy as sp


def simplify_result(result):
    result = result.doit()
    result = sp.trigsimp(result)
    result = sp.simplify(result)
    result = result.rewrite(sp.log)
    result = sp.simplify(result)
    if result.has(sp.Integral):
        raise ValueError("SymPy could not fully evaluate this integral.")
    return result


def parse_bound(value, symbols):
    if value == "-inf":
        return -sp.oo
    if value == "inf":
        return sp.oo
    return sp.sympify(value, locals=symbols)


def make_parameter_symbol(name, lower=None, upper=None):
    if str(lower) == "0":
        return sp.Symbol(name, real=True, nonnegative=True)
    return sp.Symbol(name, real=True)
