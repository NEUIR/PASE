"""finish tool：提交一个 create / repair / delete patch。"""

import json

FINISH_NAME = "finish"

_LINE_EDIT = {
    "type": "object",
    "properties": {
        "line": {"type": "integer", "minimum": 1},
        "operator": {"type": "string", "enum": ["+", "-"]},
        "content": {"type": "string"},
    },
    "required": ["line", "operator"],
    "additionalProperties": False,
}
_LINE_EDITS = {
    "type": "array",
    "description": "Sequential one-based line edits. '+' inserts content; '-' deletes the specified line.",
    "items": _LINE_EDIT,
}

_PATCH = {
    "type": "object",
    "properties": {
        "operation": {
            "type": "string", "enum": ["create", "repair", "delete"],
        },
        "name": {"type": "string", "description": "Target skill name."},
        "skill": {
            "description": "Full Markdown for create; line edits for repair.",
            "oneOf": [{"type": "string"}, _LINE_EDITS],
        },
        "program": {
            "description": "Full executable function for create; line edits for repair.",
            "oneOf": [{"type": "string"}, _LINE_EDITS],
        },
    },
    "required": ["operation", "name"],
    "additionalProperties": False,
}

FINISH_V3_SCHEMA = {
    "type": "function",
    "function": {
        "name": FINISH_NAME,
        "description": "Submit exactly one concrete skill patch.",
        "parameters": {
            "type": "object",
            "properties": {
                "patch": _PATCH,
            },
            "required": ["patch"],
            "additionalProperties": False,
        },
    },
}


def normalize_patches(captured):
    """Normalize the captured finish arguments into a patch list."""
    if not isinstance(captured, dict):
        return []
    p = captured.get("patch")
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            # Some tool-call parsers serialize repeated JSON objects into one
            # string. Recover each complete object instead of discarding all.
            decoder = json.JSONDecoder()
            values = []
            cursor = 0
            while cursor < len(p):
                while cursor < len(p) and p[cursor].isspace():
                    cursor += 1
                if cursor >= len(p):
                    break
                try:
                    value, end = decoder.raw_decode(p, cursor)
                except json.JSONDecodeError:
                    values = []
                    break
                values.append(value)
                cursor = end
            p = values
    if isinstance(p, list):
        out = []
        for x in p:
            if isinstance(x, str):
                try:
                    x = json.loads(x)
                except Exception:
                    continue
            if isinstance(x, dict):
                out.append(x)
        return out
    if isinstance(p, dict):
        return [p]
    return []
