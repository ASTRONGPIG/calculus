from copy import deepcopy


INDEFINITE_TYPES = {"indefinite_integral", "multiple_integral"}


def normalize_modeled_problem(data, upstream_type=None):
    normalized = deepcopy(data or {})
    if upstream_type != "indefinite_integral":
        return normalized

    if not _has_usable_indefinite_model(normalized):
        return normalized

    normalized["type"] = "multiple_integral"
    normalized["strategy"] = "direct"
    normalized["missing_info"] = [
        item
        for item in normalized.get("missing_info") or []
        if not _describes_missing_bounds(item)
    ]

    integrals = normalized.get("integrals")
    if not integrals:
        integrals = [{"variable": normalized["variable"]}]
        normalized["integrals"] = integrals

    for integral in integrals:
        integral["lower"] = None
        integral["upper"] = None

    confidence = normalized.get("confidence")
    if confidence is None or float(confidence) < 0.6:
        normalized["confidence"] = 0.9

    return normalized


def model_needs_repair(data, upstream_type=None):
    if upstream_type != "indefinite_integral":
        return False
    if data.get("type") not in INDEFINITE_TYPES:
        return True
    if not data.get("integrand"):
        return True

    integrals = data.get("integrals") or []
    if not integrals or any(not item.get("variable") for item in integrals):
        return True
    return bool(data.get("missing_info"))


def _has_usable_indefinite_model(data):
    if not data.get("integrand"):
        return False

    integrals = data.get("integrals") or []
    if integrals:
        return all(item.get("variable") for item in integrals)
    return bool(data.get("variable"))


def _describes_missing_bounds(value):
    text = str(value).lower()
    return any(
        marker in text
        for marker in ("bound", "limit", "lower", "upper", "???")
    )
