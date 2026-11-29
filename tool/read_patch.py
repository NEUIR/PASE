"""Reflection v3 ``read_patch`` tool definition."""

READ_PATCH_NAME = "read_patch"

READ_PATCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": READ_PATCH_NAME,
        "description": (
            "Read one historical patch, including its operation, target name, "
            "status, and complete submitted patch."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patch_id": {"type": "string", "description": "Historical patch id."},
            },
            "required": ["patch_id"],
            "additionalProperties": False,
        },
    },
}


def handler(reader):
    """Bind this tool definition to a reflection-record reader."""
    return reader.execute_patch
