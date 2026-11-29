"""Read-only access to reflection records.

The proposer uses these tools to retrieve reflection records on demand. The v3
patch protocol exposes the three resources as separate tools:

``trajectory``
    A task trace, selected by task id and conversation step numbers.
``skill``
    One current skill, selected by skill name.
``patch``
    Historical patch records, selected by patch id.

The returned value is JSON so the summary layout can evolve without changing the
tool call contract.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

class ReflectionRecordError(ValueError):
    """A user-correctable reflection-record request error."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _load_json_file(path: Path, label: str) -> Any:
    if not path.is_file():
        raise ReflectionRecordError(f"{label} is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReflectionRecordError(f"cannot load {label}: {path}: {exc}") from exc


def _find_trajectory(trajectories: list[dict[str, Any]], task_id: str) -> list[dict[str, Any]]:
    return [row for row in trajectories
            if isinstance(row, dict) and str(row.get("id")) == task_id]


def _step_map(trace: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(trace.get("conversation", []) or [], start=1):
        if not isinstance(row, dict):
            continue
        raw_step = row.get("step", index)
        try:
            step = int(raw_step)
        except (TypeError, ValueError):
            step = index
        result[step] = row
    return result


def trajectory_index(trajectories: list[dict[str, Any]]) -> str:
    """Render the compact trajectory index shown to the proposal agent."""
    blocks: list[str] = []
    for trace in trajectories:
        if not isinstance(trace, dict):
            continue
        status = str(trace.get("status", ""))
        result = trace.get("result") or ("answer correct" if status == "success" else "")
        # Large cell-by-cell diagnostics can consume the entire model context
        # before it can inspect a trajectory. Keep the stored evidence intact;
        # only the compact overview is shortened.
        if isinstance(result, str) and len(result) > 6000:
            result = (result[:3000] +
                      "\n... [Diagnostic overview truncated; use the recorded trajectory steps "
                      "for the full action and observation evidence] ...\n" +
                      result[-3000:])
        lines = [
            f"id: {trace.get('id', '')}",
            f"instruction: {trace.get('instruction', '')}",
            f"answer_range: {trace.get('answer_range', '')}",
            f"status: {status}",
            f"result: {result}",
        ]
        for index, step_data in enumerate(trace.get("conversation", []) or [], start=1):
            if not isinstance(step_data, dict):
                continue
            step = step_data.get("step", index)
            lines.append(f"step{step}: {step_data.get('reason', '')}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _trajectory_summary(trajectories: list[dict[str, Any]], task_id: str, steps: list[int]) -> list[dict[str, Any]]:
    matches = _find_trajectory(trajectories, task_id)
    if not matches:
        raise ReflectionRecordError(f"trajectory id not found: {task_id}")

    selected: list[dict[str, Any]] = []
    for trace in matches:
        by_step = _step_map(trace)
        selected_steps = sorted(by_step) if not steps else steps
        for step in selected_steps:
            if step not in by_step:
                continue
            step_data = by_step[step]
            selected.append({
                "step": step,
                "action": step_data.get("action", ""),
                "observation": step_data.get("observation", ""),
            })
    return selected


def _number_lines(text: str) -> str:
    """Annotate physical one-based lines, including blank lines."""
    lines = text.splitlines()
    if not lines:
        return "(empty)"
    return "\n".join(f"line {index}: {line}" for index, line in enumerate(lines, 1))


def _skill_summary(skills: list[dict[str, Any]], skill_id: str) -> dict[str, Any]:
    from infer.spreadsheetbench.skill_infer import normalize_skill, validate_program
    for item in skills if isinstance(skills, list) else []:
        if not isinstance(item, dict) or str(item.get("name")) != skill_id:
            continue
        try:
            source = normalize_skill(item)["program"]
        except ValueError as exc:
            raise ReflectionRecordError(str(exc)) from exc
        error = validate_program(source, skill_id) if source.strip() else None
        if error:
            raise ReflectionRecordError(f"invalid program: {error}")
        return {"name": item.get("name", skill_id),
                "skill": _number_lines(item["skill"]),
                "program": _number_lines(source)}
    raise ReflectionRecordError(f"skill id not found: {skill_id}")


def _load_history(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReflectionRecordError(f"cannot load history: {path}: {exc}") from exc
    if not isinstance(value, list):
        raise ReflectionRecordError(f"history must be a JSON list: {path}")
    return [row for row in value if isinstance(row, dict)]


def _history_id(item: dict[str, Any], index: int) -> str:
    value = str(item.get("id") or "")
    old_match = re.fullmatch(r"(?:history_|iter_)(\d+)", value)
    if old_match:
        return f"iter{int(old_match.group(1)) + 1}"
    return value or f"iter{index + 1}"


def _history_status(item: dict[str, Any]) -> str:
    status = item.get("status")
    if status is not None:
        return str(status)
    result = item.get("result")
    if result in {"pass", "no_pass"}:
        return str(result)
    return "unknown"


def _patch_operation(item: dict[str, Any]) -> str:
    action = str(item.get("operation", item.get("action", "")))
    return {
        "create": "create", "add": "add", "edit": "repair",
        "create_program": "add_program", "edit_program": "repair_program",
    }.get(action, action)


def _history_patch(item: dict[str, Any]) -> dict[str, Any]:
    if isinstance(item.get("patch"), dict):
        raw = dict(item["patch"])
    elif isinstance(item.get("proposal"), dict):
        raw = dict(item["proposal"])
    else:
        # Legacy records stored the patch and validation metadata in the same object.
        metadata = {"id", "status", "result", "mode", "score", "prev_score", "validation_errors"}
        raw = {key: value for key, value in item.items() if key not in metadata}

    # Normalize the previous v3 field names when exposing historical records to
    # the new read_patch tool. This keeps old evidence readable without exposing
    # the retired finish schema to the proposer.
    if "operation" in raw and "skill" in raw:
        return raw
    operation = {"add": "create", "edit": "repair", "create_program": "create",
                 "edit_program": "repair"}.get(raw.get("action"), raw.get("action"))
    patch = {"operation": operation, "name": raw.get("name", "")}
    if operation == "create":
        if "skill" in raw or "skill_content" in raw:
            patch["skill"] = raw.get("skill", raw.get("skill_content", ""))
        if "program" in raw:
            patch["program"] = raw["program"]
    elif operation == "repair":
        if "skill" in raw or "skill_edits" in raw:
            patch["skill"] = raw.get("skill", raw.get("skill_edits", []))
        if "program" in raw or "program_edits" in raw:
            patch["program"] = raw.get("program", raw.get("program_edits", []))
    return patch


def normalize_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap submitted patches without adding, renaming, or filling patch fields."""
    return [{"id": _history_id(item, index), "status": _history_status(item),
             "patch": _history_patch(item)} for index, item in enumerate(history)]


def patch_index(history_path: Path | None) -> str:
    lines = []
    for index, item in enumerate(_load_history(history_path)):
        patch = _history_patch(item)
        lines.append(
            f"id: {_history_id(item, index)}\n"
            f"operation: {_patch_operation(patch)}\n"
            f"name: {patch.get('name', '')}\n"
            f"status: {_history_status(item)}"
        )
    return "\n\n".join(lines) or "(none)"


def _patch_summary(history: list[dict[str, Any]], patch_id: str) -> dict[str, Any]:
    for item in normalize_history(history):
        if patch_id in {item["id"], str(item["patch"].get("name", ""))}:
            return item
    raise ReflectionRecordError(f"patch id not found: {patch_id}")


class ReflectionRecordTool:
    """Bound reflection-record handler for external reflection records."""

    def __init__(self, workspace: str | Path, history_path: str | Path | None = None,
                 trajectory_path: str | Path | None = None,
                 skill_path: str | Path | None = None):
        self.workspace = Path(workspace).resolve()
        self.trajectory_path = Path(trajectory_path).resolve() if trajectory_path else None
        self.skill_path = Path(skill_path).resolve() if skill_path else None
        # A fresh run has no history unless explicitly supplied.
        self.history_path = Path(history_path).resolve() if history_path else None
        self._trajectories = None
        self._skills = None

    def _load_records(self):
        if self._trajectories is None:
            if self.trajectory_path is None:
                raise ReflectionRecordError("trajectory_path is required")
            value = _load_json_file(self.trajectory_path, "trajectory records")
            if not isinstance(value, list):
                raise ReflectionRecordError("trajectory records must be a JSON list")
            self._trajectories = value
        if self._skills is None:
            if self.skill_path is None:
                raise ReflectionRecordError("skill_path is required")
            value = _load_json_file(self.skill_path, "current skill")
            if not isinstance(value, list):
                raise ReflectionRecordError("current skill must be a JSON list")
            self._skills = value

    def trajectory_index(self) -> str:
        self._load_records()
        return trajectory_index(self._trajectories)

    def skill_index(self) -> str:
        self._load_records()
        names = [str(item.get("name")) for item in self._skills
                 if isinstance(item, dict) and item.get("name")]
        return "\n".join(names) or "(none)"

    def patch_index(self) -> str:
        return patch_index(self.history_path)

    def read(self, request: dict[str, Any]) -> Any:
        if not isinstance(request, dict):
            raise ReflectionRecordError("request must be an object")
        resource_type = request.get("type")
        resource_id = request.get("id")
        if resource_type not in {"trajectory", "skill", "patch"}:
            raise ReflectionRecordError("type must be trajectory, skill, or patch")
        if not isinstance(resource_id, str) or not resource_id:
            raise ReflectionRecordError("id must be a non-empty string")

        if resource_type == "trajectory":
            self._load_records()
            raw_steps = request.get("step")
            if not isinstance(raw_steps, list) or any(
                isinstance(step, bool) or not isinstance(step, int) for step in raw_steps
            ):
                raise ReflectionRecordError("trajectory requires step as a list of integers")
            if any(step < 1 for step in raw_steps):
                raise ReflectionRecordError("trajectory step numbers must be positive")
            return _trajectory_summary(self._trajectories, resource_id, raw_steps)
        if "step" in request:
            raise ReflectionRecordError(f"step is only valid for trajectory, not {resource_type}")
        if resource_type == "skill":
            self._load_records()
            return _skill_summary(self._skills, resource_id)
        return _patch_summary(_load_history(self.history_path), resource_id)

    def execute(self, request: dict[str, Any]) -> str:
        try:
            return _json(self.read(request))
        except ReflectionRecordError as exc:
            return _json({"ok": False, "error": str(exc)})

    def execute_trajectory(self, request: dict[str, Any]) -> str:
        """Handle the v3 ``read_trajectory`` request shape."""
        return self.execute({
            "type": "trajectory",
            "id": request.get("traj_id"),
            "step": request.get("steps"),
        })

    def execute_skill(self, request: dict[str, Any]) -> str:
        """Handle the v3 ``read_skill`` request shape."""
        return self.execute({"type": "skill", "id": request.get("skill_name")})

    def execute_patch(self, request: dict[str, Any]) -> str:
        """Handle the v3 ``read_patch`` request shape."""
        return self.execute({"type": "patch", "id": request.get("patch_id")})
