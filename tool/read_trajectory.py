"""Reflection v3 ``read_trajectory`` tool definition."""

READ_TRAJECTORY_NAME = "read_trajectory"

READ_TRAJECTORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": READ_TRAJECTORY_NAME,
        "description": (
            "Read selected steps from one execution trajectory. Returns the raw "
            "action and observation for each requested step."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "traj_id": {"type": "string", "description": "Trajectory id."},
                "steps": {
                    "type": "array", "items": {"type": "integer", "minimum": 1},
                    "description": "One-based trajectory step numbers to read.",
                },
            },
            "required": ["traj_id", "steps"],
            "additionalProperties": False,
        },
    },
}


def handler(reader):
    """Bind this tool definition to a reflection-record reader."""
    return reader.execute_trajectory
