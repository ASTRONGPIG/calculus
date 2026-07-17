from ..common import format_json


_INTERNAL_FIELDS = {"raw", "source", "validation"}


def format_extraction_json(extracted):
    public_result = {
        key: value
        for key, value in extracted.items()
        if key not in _INTERNAL_FIELDS
    }
    return format_json(public_result)
