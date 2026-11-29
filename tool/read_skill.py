"""Reflection v3 ``read_skill`` tool definition."""

READ_SKILL_NAME = "read_skill"

READ_SKILL_SCHEMA = {
    "type": "function",
    "function": {
        "name": READ_SKILL_NAME,
        "description": (
            "Read one current skill, including its Markdown document and optional "
            "linked executable program. Both are returned with one-based physical "
            "line numbers; blank lines are included and line labels are annotations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "Current skill name."},
            },
            "required": ["skill_name"],
            "additionalProperties": False,
        },
    },
}


def handler(reader):
    """Bind this tool definition to a reflection-record reader."""
    return reader.execute_skill
