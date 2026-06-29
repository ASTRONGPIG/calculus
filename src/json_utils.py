import json
import re


def load_json_from_llm(parsed):
    if isinstance(parsed, dict):
        return parsed

    text = clean_json_text(str(parsed))
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "LLM returned invalid JSON after cleanup: "
            f"{exc.msg} at line {exc.lineno}, column {exc.colno}. "
            f"Near: {json_error_context(text, exc.pos)}"
        ) from exc


def clean_json_text(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    text = extract_balanced_json(text)

    replacements = {
        "\ufeff": "",
        "：": ":",
        "，": ",",
        "“": '"',
        "”": '"',
        "‘": '"',
        "’": '"',
        "None": "null",
        "True": "true",
        "False": "false",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(
        r'("[A-Za-z_][A-Za-z0-9_]*")\s+(?=["{\[\-0-9]|null|true|false)',
        r"\1: ",
        text,
    )
    text = re.sub(
        r'("[A-Za-z_][A-Za-z0-9_]*")\s*\?\s*(?=["{\[\-0-9]|null|true|false)',
        r"\1: ",
        text,
    )
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text.strip()


def extract_balanced_json(text):
    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]

    return text[start:]


def json_error_context(text, pos, radius=80):
    start = max(0, pos - radius)
    end = min(len(text), pos + radius)
    return repr(text[start:end])
