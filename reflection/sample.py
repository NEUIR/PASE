#!/usr/bin/env python3
"""采样任务、整理轨迹并生成失败用例的单元格诊断。"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_eval(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"评测文件必须是 JSON 数组: {path}")
    rows = [row for row in data if isinstance(row, dict) and "id" in row]
    if len(rows) != len(data):
        print(f"警告: 忽略 {len(data) - len(rows)} 条缺少 id 的评测记录")
    return rows


def sample_rows(
    rows: list[dict[str, Any]], n_success: int, n_fail: int, seed: int
) -> tuple[list[tuple[dict[str, Any], str]], dict[str, int]]:
    """采样并在内存中保留状态，避免之后再次根据 eval 推断状态。"""
    if n_success < 0 or n_fail < 0:
        raise ValueError("n-success 和 n-fail 必须是非负整数")

    success = [row for row in rows if row.get("hard_restriction") == 1]
    failure = [row for row in rows if row.get("hard_restriction") != 1]
    rng = random.Random(seed)
    selected_success = rng.sample(success, min(n_success, len(success)))
    selected_fail = rng.sample(failure, min(n_fail, len(failure)))
    selected = [(row, "success") for row in selected_success]
    selected.extend((row, "fail") for row in selected_fail)
    return selected, {
        "available_success": len(success),
        "available_fail": len(failure),
        "selected_success": len(selected_success),
        "selected_fail": len(selected_fail),
    }


def _safe_task_id(task_id: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]", "_", str(task_id))


def resolve_ground_truth(dataset_path: Path, entry: dict[str, Any], case_idx: int) -> Path | None:
    case_id = str(entry["id"])
    case_dir = dataset_path / str(entry["spreadsheet_path"])
    n = case_idx + 1
    candidates = [
        case_dir / f"{n}_{case_id}_answer.xlsx",
        case_dir / f"{n}_{case_id}_golden.xlsx",
    ]
    if case_idx == 0:
        candidates.append(case_dir / "golden.xlsx")
    return next((path for path in candidates if path.is_file()), None)


def resolve_input(dataset_path: Path, entry: dict[str, Any], case_idx: int) -> Path | None:
    case_id = str(entry["id"])
    case_dir = dataset_path / str(entry["spreadsheet_path"])
    n = case_idx + 1
    candidates = [
        case_dir / f"{n}_{case_id}_input.xlsx",
        case_dir / f"{n}_{case_id}_init.xlsx",
    ]
    if case_idx == 0:
        candidates.append(case_dir / "initial.xlsx")
    return next((path for path in candidates if path.is_file()), None)


def _tool_observation(content: Any) -> Any:
    """Extract the useful observation text from an exec_bash(_skill) result."""
    text = str(content or "")
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text
    if isinstance(payload, dict):
        return payload.get("output", text)
    return text


def _structured_conversation(conversation: list[Any]) -> list[dict[str, Any]]:
    """Convert OpenAI messages into one structured record per tool step."""
    steps: list[dict[str, Any]] = []
    next_tool_index = 0
    for index, message in enumerate(conversation):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            if not isinstance(function, dict):
                continue
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}

            # agent_loop appends one tool message for each tool call. Match the
            # next such message while tolerating any non-tool assistant text.
            observation: Any = ""
            search_from = max(index + 1, next_tool_index)
            for tool_index in range(search_from, len(conversation)):
                candidate = conversation[tool_index]
                if isinstance(candidate, dict) and candidate.get("role") == "tool":
                    observation = _tool_observation(candidate.get("content"))
                    next_tool_index = tool_index + 1
                    break

            skill_use = arguments.get("skill", [])
            if not isinstance(skill_use, list):
                skill_use = []
            steps.append({
                "step": len(steps) + 1,
                "action": str(arguments.get("command", "")),
                "reason": str(arguments.get("reason", "")),
                "skill_use": skill_use,
                "observation": observation,
            })
    return steps


def load_conversations(output_path: Path) -> dict[tuple[str, int], list[dict[str, Any]]]:
    conversations = {}
    for path in sorted(output_path.glob("conv_*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                task_id = str(row.get("id", ""))
                test_case = row.get("test_case")
                conversation = row.get("conversation")
                if task_id and isinstance(test_case, int) and isinstance(conversation, list):
                    conversations[task_id, test_case] = _structured_conversation(conversation)
    return conversations


def materialize_artifacts(
    workspace: Path, output_path: Path, dataset_path: Path, entry: dict[str, Any], case_idx: int
) -> dict[str, str | None]:
    if not entry.get("spreadsheet_path"):
        return {"input": None, "answer": None, "output": None}

    case_id = str(entry["id"])
    source_paths: dict[str, Path | None] = {
        "input": resolve_input(dataset_path, entry, case_idx),
        "answer": resolve_ground_truth(dataset_path, entry, case_idx),
        "output": output_path / f"{case_idx + 1}_{case_id}_output.xlsx",
    }
    task_rel_dir = Path("tasks") / _safe_task_id(case_id)
    task_dir = workspace / task_rel_dir
    task_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str | None] = {}
    for key, source in source_paths.items():
        destination = task_dir / f"{key}.xlsx"
        if source is not None and source.is_file():
            shutil.copy2(source, destination)
            result[key] = str((task_rel_dir / f"{key}.xlsx").as_posix())
        else:
            # A failed run may produce no output. Never expose a stale file
            # left by an earlier materialization of this task.
            if destination.is_file():
                destination.unlink()
            result[key] = None
    return result


def _format_result_value(value: Any) -> str:
    """Render the full data_only cell value with its original Python type."""
    if value is None or isinstance(value, (bool, int, float)):
        text = str(value)
    else:
        text = json.dumps(str(value), ensure_ascii=False)
    return f"{text}({type(value).__name__})"


def _format_case_result(range_results: list[dict[str, Any]]) -> str:
    """Render compare_workbooks results grouped by sheet and cell."""
    failed_ranges = [rr for rr in range_results if not rr.get("passed")]
    mismatches = [
        mismatch
        for rr in failed_ranges
        for mismatch in (rr.get("mismatches") or [])
    ]
    if not mismatches:
        messages = [str(rr.get("message") or "mismatch") for rr in failed_ranges]
        return "Answer mismatch:\n" + "\n".join(messages)

    by_sheet: dict[str, list[dict[str, Any]]] = {}
    for rr in failed_ranges:
        range_name = str(rr.get("range") or "")
        sheet = range_name.split("!", 1)[0].strip("'") if "!" in range_name else "?"
        by_sheet.setdefault(sheet, []).extend(rr.get("mismatches") or [])

    lines = [f"Answer mismatch ({len(mismatches)} cell(s)):"]
    for sheet, sheet_mismatches in by_sheet.items():
        lines.append(f"{sheet}:")
        for mismatch in sheet_mismatches:
            cell = mismatch.get("cell", "?")
            actual = _format_result_value(mismatch.get("actual_raw"))
            expected = _format_result_value(mismatch.get("expected_raw"))
            lines.append(f"{cell}: output={actual} golden={expected}")
    return "\n".join(lines)


def select_case_and_diagnostics(
    output_path: Path, dataset_path: Path, entry: dict[str, Any], status: str,
    test_case_results: list[int],
) -> tuple[int, str]:
    if status == "success":
        return 0, "answer correct"
    failed_cases = [idx for idx, passed in enumerate(test_case_results) if passed == 0]
    candidate_cases = failed_cases or range(3)
    first_case = candidate_cases[0]
    if not entry.get("spreadsheet_path"):
        return first_case, "Answer mismatch: spreadsheet path is missing"
    answer_position = str(entry.get("answer_position") or "").strip()
    if not answer_position:
        return first_case, "Answer mismatch: answer position is empty"
    try:
        from reflection.evaluate_output import compare_workbooks
    except ImportError as exc:
        print(f"警告: 无法导入工作簿比较器: {exc}", file=sys.stderr)
        return first_case, "Answer mismatch: unable to import workbook comparator"

    case_id = str(entry["id"])
    fallback = "Answer mismatch: output or golden workbook is unavailable"
    for case_idx in candidate_cases:
        golden_path = resolve_ground_truth(dataset_path, entry, case_idx)
        output_file = output_path / f"{case_idx + 1}_{case_id}_output.xlsx"
        if golden_path is None or not output_file.is_file():
            continue
        if case_idx == first_case:
            fallback = "Answer mismatch: no cell-level diagnostic for this case"
        try:
            _passed, _summary, range_results = compare_workbooks(
                str(golden_path), str(output_file), answer_position
            )
        except Exception as exc:
            print(f"警告: {case_id}/{case_idx + 1} 工作簿比较失败: {exc}", file=sys.stderr)
            continue
        if any(not rr.get("passed") for rr in range_results):
            return case_idx, _format_case_result(range_results)
    return first_case, fallback


def load_skill_variable(skill_dir: Path | None) -> list[dict[str, str]]:
    """Read Markdown plus optional executable programs without importing them."""
    from infer.spreadsheetbench.skill_infer import load_skill_directory
    return load_skill_directory(skill_dir) if skill_dir and skill_dir.is_dir() else []


def build_workspace(
    selected: list[tuple[dict[str, Any], str]],
    output_path: Path,
    dataset_path: Path,
    workspace: Path,
    iteration: int,
    skill_dir: Path | None = None,
    trajectory_path: Path | None = None,
    skill_file: Path | None = None,
) -> int:
    workspace.mkdir(parents=True, exist_ok=True)
    index_path = workspace / "INDEX.md"
    if index_path.is_file():
        index_path.unlink()

    dataset_file = dataset_path / "dataset.json"
    dataset = {str(row["id"]): row for row in load_json(dataset_file)} if dataset_file.is_file() else {}
    conversations = load_conversations(output_path)
    traces: list[dict[str, Any]] = []
    for eval_row, status in selected:
        task_id = str(eval_row["id"])
        entry = dataset.get(task_id, {})
        case_idx, diagnostics = select_case_and_diagnostics(
            output_path, dataset_path, entry, status, eval_row.get("test_case_results") or []
        )
        test_case = case_idx + 1
        artifacts = materialize_artifacts(workspace, output_path, dataset_path, entry, case_idx)
        traces.append(
            {
                "id": task_id,
                "test_case": test_case,
                "instruction": entry.get("instruction", ""),
                "answer_range": str(entry.get("answer_position") or "").strip(),
                "conversation": conversations.get((task_id, test_case), []),
                "status": status,
                "result": diagnostics,
                "input": artifacts["input"],
            }
        )

    skill = load_skill_variable(skill_dir)
    if skill_file is not None and not skill_file.exists():
        skill_file.parent.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8")
    if trajectory_path is not None:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if trajectory_path.is_file():
            existing = json.loads(trajectory_path.read_text(encoding="utf-8"))
        for trace in traces:
            trace["iteration"] = iteration
        existing.extend(traces)
        trajectory_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        raise ValueError("trajectory_path is required; reflection state is external")
    return len(traces)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="采样成功/失败任务，并在 workspace 外维护 reflection state。"
    )
    parser.add_argument("--eval-file", required=True, help="evaluation.py 生成的 JSON 文件")
    parser.add_argument("--output-path", required=True, help="推理输出目录，含 conv 和 output.xlsx")
    parser.add_argument("--dataset-path", "--dataset_path", required=True, help="包含 dataset.json 的数据目录")
    parser.add_argument("--skill-dir", default=None, help="当前 skill 目录，序列化为 skill 变量")
    parser.add_argument("--tmp-root", required=True, help="Explorer workspace 根目录")
    parser.add_argument("--trajectory-file", required=True,
                        help="workspace 外的 trajectory JSON 文件路径")
    parser.add_argument("--skill-file", required=True,
                        help="workspace 外的 current skill JSON 文件路径")
    parser.add_argument("--iter", type=int, required=True, help="轨迹变量编号，例如 1")
    parser.add_argument("--n-success", type=int, default=8, help="采样成功任务数，默认 8")
    parser.add_argument("--n-fail", type=int, default=8, help="采样失败任务数，默认 8")
    parser.add_argument("--seed", type=int, default=20, help="随机种子，默认 20")
    args = parser.parse_args()

    eval_path = Path(args.eval_file).resolve()
    output_path = Path(args.output_path).resolve()
    workspace = Path(args.tmp_root).resolve()
    trajectory_path = Path(args.trajectory_file).resolve()
    skill_file = Path(args.skill_file).resolve()
    dataset_path = Path(args.dataset_path).resolve()
    skill_dir = Path(args.skill_dir).resolve() if args.skill_dir else None
    if not eval_path.is_file():
        parser.error(f"评测文件不存在: {eval_path}")
    if not output_path.is_dir():
        parser.error(f"推理输出目录不存在: {output_path}")
    if not (dataset_path / "dataset.json").is_file():
        parser.error(f"数据集文件不存在: {dataset_path / 'dataset.json'}")

    rows = load_eval(eval_path)
    selected, counts = sample_rows(rows, args.n_success, args.n_fail, args.seed)
    n_traces = build_workspace(
        selected, output_path, dataset_path, workspace, args.iter, skill_dir,
        trajectory_path, skill_file
    )
    if counts["selected_success"] < args.n_success or counts["selected_fail"] < args.n_fail:
        print("警告: 可用任务少于请求数量，已按实际数量采样")
    print(
        f"sampled {counts['selected_success']} success + {counts['selected_fail']} fail "
        f"from {counts['available_success']} success + {counts['available_fail']} fail"
    )
    print(f"seed={args.seed}; ids={[str(row['id']) for row, _status in selected]}")
    print(f"workspace={workspace}; traces={n_traces}; trajectory={trajectory_path}; skill={skill_file}")


if __name__ == "__main__":
    main()
