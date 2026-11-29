"""Validate one success/fail candidate, optionally without committing it."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from infer.spreadsheetbench.skill_infer import (
    normalize_skill, validate_patch, validate_skill_content, write_skill_directory,
)
from tool.reflection_records import normalize_history


def _load_config(config_file=None):
    import yaml
    path = Path(config_file) if config_file else ROOT / "config.yaml"
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"配置文件不存在: {path}")
    return str(path), yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _load_json_list(path: Path, label: str, allow_object: bool = False):
    if not path.is_file():
        raise RuntimeError(f"{label} 不存在: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{label} 不是有效 JSON: {path}") from exc
    if allow_object and isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        raise ValueError(f"{label} 必须是 list")
    return value


def _apply_line_edits(text: str, edits: list[dict], field: str) -> tuple[str, list[str]]:
    """Apply sequential one-based line edits and return updated text plus errors."""
    lines = text.splitlines()
    errors = []
    for index, edit in enumerate(edits, start=1):
        line = edit.get("line")
        operator = edit.get("operator")
        content = edit.get("content", "")
        if operator == "+":
            position = line - 1
            if position < 0 or position > len(lines):
                errors.append(f"{field}[{index}]: insertion line {line} is out of range")
                continue
            inserted = content.splitlines()
            lines[position:position] = inserted
        elif operator == "-":
            if line < 1 or line > len(lines):
                errors.append(f"{field}[{index}]: deletion line {line} is out of range")
                continue
            if content and lines[line - 1] != content:
                errors.append(f"{field}[{index}]: line {line} does not match the supplied content")
                continue
            del lines[line - 1]
        else:
            errors.append(f"{field}[{index}]: operator must be '+' or '-'")
    return "\n".join(lines), errors


def _component_after_patch(current: str, edits: list[dict] | None, field: str):
    """Resolve one component exclusively through sequential line edits."""
    if not edits:
        return current, []
    return _apply_line_edits(current, edits, field)


def apply_proposals(skill: list[dict], proposals: list[dict]):
    """Apply v3 line patches against a copy of the current skill state."""
    current = [normalize_skill(item) for item in skill if isinstance(item, dict)]
    by_name = {str(item.get("name")): item for item in current}
    problems = []
    applied = 0
    for index, proposal in enumerate(proposals):
        if not isinstance(proposal, dict):
            continue
        problem = validate_patch(proposal)
        if problem:
            problems.append(f"proposal {index + 1}: {problem}")
            continue
        name = str(proposal.get("name", "")).strip()
        operation = proposal.get("operation")
        if not name:
            problems.append(f"proposal {index + 1}: missing name")
            continue
        if operation == "create":
            if name in by_name:
                problems.append(f"proposal {index + 1} ({name}): already exists")
                continue
            content = proposal["skill"]
            program = proposal.get("program", "")
            item = {"name": name, "skill": content, "program": program}
            content_problem = validate_skill_content(
                content, bool(program.strip()), require_frontmatter=True)
            if content_problem:
                problems.append(f"proposal {index + 1} ({name}): {content_problem}")
                continue
            if program.strip():
                from infer.spreadsheetbench.skill_infer import validate_program
                program_problem = validate_program(program, name)
                if program_problem:
                    problems.append(f"proposal {index + 1} ({name}): {program_problem}")
                    continue
            current.append(item)
            by_name[name] = item
            applied += 1
        elif operation == "repair":
            item = by_name.get(name)
            if item is None:
                problems.append(f"proposal {index + 1} ({name}): skill not found")
                continue
            content, content_errors = _component_after_patch(
                item["skill"], proposal.get("skill"), "skill")
            source, program_errors = _component_after_patch(
                item.get("program", ""), proposal.get("program"), "program")
            if content_errors or program_errors:
                problems.extend(f"proposal {index + 1} ({name}): {error}"
                                for error in content_errors + program_errors)
                continue
            problem = validate_skill_content(content, bool(source.strip()))
            if problem:
                problems.append(f"proposal {index + 1} ({name}): {problem}")
                continue
            if source.strip():
                from infer.spreadsheetbench.skill_infer import validate_program
                program_problem = validate_program(source, name)
                if program_problem:
                    problems.append(f"proposal {index + 1} ({name}): {program_problem}")
                    continue
            item["skill"] = content
            item["program"] = source
            applied += 1
        elif operation == "delete":
            item = by_name.get(name)
            if item is None:
                problems.append(f"proposal {index + 1} ({name}): skill not found")
                continue
            current.remove(item)
            by_name.pop(name, None)
            applied += 1
        else:
            problems.append(f"proposal {index + 1} ({name}): invalid operation {operation!r}")
    return current, applied, problems


def _materialize_skill(skill: list[dict], directory: Path):
    write_skill_directory(skill, directory)


def _run_score(skill, config_abs, dataset, dataset_path, model, work_root: Path, *, test_cases=None):
    skill_dir = work_root / "skill"
    _materialize_skill(skill, skill_dir)
    output_dir = work_root / "inference"
    subprocess.run([
        sys.executable, "-u", str(ROOT / "infer" / "spreadsheetbench" / "skill_infer.py"),
        "--config", config_abs, "--skill", str(skill_dir), "--dataset", dataset,
        "--dataset_path", str(Path(dataset_path).resolve()),
        "--output-dir", str(output_dir),
    ], check=True, cwd=str(ROOT))
    evaluate = [
        sys.executable, "-u", str(ROOT / "eval" / "spreadsheetbench" / "evaluation.py"),
        "--dataset_path", str(Path(dataset_path).resolve()), "--output_path", str(output_dir),
        "--result-path", str(work_root / "eval.json"),
    ]
    if test_cases is not None:
        evaluate.extend(["--test-cases", str(test_cases)])
    subprocess.run(evaluate, check=True, cwd=str(ROOT))
    eval_path = work_root / "eval.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    return (sum(1 for row in data if row.get("hard_restriction") == 1) / len(data)) if data else 0.0


def _write_current_skill(skill_path: Path, skill: list[dict]):
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = skill_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(skill_path)


def _write_result(record_dir: Path, prev_score: float, score: float | None,
                  effective: bool, problems=()):
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "validate_result.json").write_text(
        json.dumps({"prev_score": prev_score, "unified_score": score, "effective": effective,
                    "validation_errors": list(problems)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


def _write_history(path, iteration, proposal, effective, *, mode):
    if mode not in {"success", "fail"}:
        raise ValueError("history mode must be success or fail")
    if not path or proposal.get("operation") not in {"create", "repair", "delete"}:
        return
    history_path = Path(path)
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    history = normalize_history(history)
    status = "pass" if effective else "no_pass"
    row = {"id": f"iter{iteration}_{mode}", "status": status, "patch": dict(proposal)}
    for index, previous in enumerate(history):
        if previous.get("id") == row["id"]:
            history[index] = row
            break
    else:
        history.append(row)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = history_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(history_path)


def main(argv=None):
    parser = argparse.ArgumentParser("validate：验证一个 success/fail patch；可仅评估而不提交")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--skill-file", required=True,
                        help="workspace 外的 current skill JSON 文件路径")
    parser.add_argument("--proposal-file", required=True,
                        help="本次 proposal JSON 文件路径；不存在时视为无 proposal")
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--mode", choices=("success", "fail"), default="fail")
    parser.add_argument("--eval-only", action="store_true",
                        help="只保存候选和验证结果，不更新 current skill 或 history")
    parser.add_argument("--proposal-index", type=int, default=None,
                        help="指定候选索引；每个分支只有一个 patch，索引为 0")
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset", default="run", help="输出目录标签")
    parser.add_argument("--dataset-path", "--dataset_path", required=True,
                        help="包含 dataset.json 的验证数据目录")
    parser.add_argument("--test-cases", type=int, choices=(1, 3), help="每题需评估的用例数")
    parser.add_argument("--prev-score", type=float, required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--history-out", default=None)
    parser.add_argument("--tmp-root", default=None)
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    skill_path = Path(args.skill_file).resolve()
    proposal_path = Path(args.proposal_file).resolve()
    dataset_path = Path(args.dataset_path).resolve()
    skill = _load_json_list(skill_path, "current skill")
    proposals = _load_json_list(proposal_path, "proposal", allow_object=True) if proposal_path.is_file() else []
    record_dir = (Path(args.output_dir).resolve() if args.output_dir
                  else skill_path.parent / f"validate_{args.iteration}_{args.mode}")
    if len(proposals) != 1 or not isinstance(proposals[0], dict):
        _write_result(record_dir, args.prev_score, None, False,
                      ["Each branch requires exactly one valid proposal/patch"])
        return
    if args.proposal_index is not None:
        if args.proposal_index < 0 or args.proposal_index >= len(proposals):
            proposals = []
        else:
            proposals = [proposals[args.proposal_index]]
    candidates = [p for p in proposals if isinstance(p, dict)]
    print(f"iter{args.iteration}_{args.mode}: proposals={len(candidates)}, prev={args.prev_score:.4f}")
    if not candidates:
        _write_result(record_dir, args.prev_score, None, False, ["No candidate selected"])
        return
    candidate, applied, problems = apply_proposals(skill, candidates)
    print(f"applied={applied}/{len(candidates)}")
    if problems:
        print("\n".join(problems))
    if applied == 0:
        _write_result(record_dir, args.prev_score, None, False, problems)
        if not args.eval_only:
            _write_history(args.history_out, args.iteration, candidates[0], False,
                           mode=args.mode)
        return
    config_abs, cfg = _load_config(args.config)
    model = cfg.get("llm", {}).get("model", "")
    if not model:
        raise SystemExit("未配置 llm.model")
    tmp_root = Path(args.tmp_root or (skill_path.parent / f"validate_tmp_{args.iteration}_{args.mode}")).absolute()
    if tmp_root.is_symlink() or (
        tmp_root.exists() and (not tmp_root.is_dir() or any(tmp_root.iterdir()))
    ):
        parser.error(f"候选目录不可用或已有内容，未覆盖: {tmp_root}；请指定新的 --tmp-root")
    tmp_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".validate-", dir=tmp_root.parent) as temp_dir:
        staged = Path(temp_dir) / "candidate"
        staged.mkdir()
        score = _run_score(candidate, config_abs, args.dataset, dataset_path, model, staged,
                           test_cases=args.test_cases)
        staged.rename(tmp_root)
    effective = score >= args.prev_score
    _write_current_skill(record_dir / "candidate_skill.json", candidate)
    if effective:
        if not args.eval_only:
            _write_current_skill(skill_path, candidate)
        print(f"passed: {score:.4f} >= {args.prev_score:.4f}")
    else:
        print(f"rejected: {score:.4f} < {args.prev_score:.4f}")
    _write_result(record_dir, args.prev_score, score, effective)
    if not args.eval_only:
        _write_history(args.history_out, args.iteration, candidates[0], effective,
                       mode=args.mode)


if __name__ == "__main__":
    main()
