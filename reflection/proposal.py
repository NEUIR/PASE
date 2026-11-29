"""Propose a skill patch from trajectories, current skills, and patch history."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vllm_api import load_config, Opt, set_llm_concurrency, set_rpm_limit
from tool.agent_loop import agent_loop
from tool.finish import FINISH_V3_SCHEMA, FINISH_NAME, normalize_patches
from tool.reflection_records import ReflectionRecordTool
from tool.read_patch import READ_PATCH_NAME, READ_PATCH_SCHEMA
from tool.read_skill import READ_SKILL_NAME, READ_SKILL_SCHEMA
from tool.read_trajectory import READ_TRAJECTORY_NAME, READ_TRAJECTORY_SCHEMA

PROPOSAL_PROMPT = (_DIR / "prompts" / "proposal.txt").read_text(encoding="utf-8")
SUCCESS_PROPOSAL_PROMPT = (_DIR / "prompts" / "success_proposal.txt").read_text(encoding="utf-8")
FAIL_PROPOSAL_PROMPT = (_DIR / "prompts" / "fail_proposal.txt").read_text(encoding="utf-8")


def run_explorer(workspace, opt, max_turns, mode="mixed", history_path=None,
                 trajectory_path=None, skill_path=None):
    prompt_template = {
        "success": SUCCESS_PROPOSAL_PROMPT,
        "fail": FAIL_PROPOSAL_PROMPT,
        "mixed": PROPOSAL_PROMPT,
    }[mode]
    reader = ReflectionRecordTool(
        workspace,
        history_path=history_path,
        trajectory_path=trajectory_path,
        skill_path=skill_path,
    )
    prompt = prompt_template + "\n\n## Trajectory\n\n" + reader.trajectory_index() + "\n\n" \
        "## Skill\n\n" + reader.skill_index() + "\n\n" \
        "## Historical patches\n\n" + reader.patch_index()
    messages = [{"role": "user", "content": prompt}]
    result = agent_loop(
        messages,
        opt,
        None,
        max_turns,
        tools=[READ_TRAJECTORY_SCHEMA, READ_SKILL_SCHEMA,
               READ_PATCH_SCHEMA, FINISH_V3_SCHEMA],
        tool_names=(),
        capture_tools=(FINISH_NAME,),
        tool_handlers={
            READ_TRAJECTORY_NAME: reader.execute_trajectory,
            READ_SKILL_NAME: reader.execute_skill,
            READ_PATCH_NAME: reader.execute_patch,
        },
        obs_limit=0,
    )
    return messages, normalize_patches(result["captured"])


def main():
    parser = argparse.ArgumentParser("proposal：轨迹反思 → skill patch")
    parser.add_argument("--config", default=None)
    parser.add_argument("--workspace", required=True,
                        help="sample 构建的任务工作区")
    parser.add_argument("--results-dir", default=None,
                        help="proposal 中间结果目录")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--mode", choices=("success", "fail", "mixed"), default="mixed")
    parser.add_argument("--output", default=None, help="summary 输出路径")
    parser.add_argument("--history-file", default=None,
                        help="本次实验的历史 patch JSON")
    parser.add_argument("--trajectory-file", required=True,
                        help="trajectory JSON 文件路径")
    parser.add_argument("--skill-file", required=True,
                        help="current skill JSON 文件路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    opt = Opt(cfg.get("llm", {}))
    opt.max_turn_num = cfg.get("max_turns", 30)
    set_llm_concurrency(cfg.get("llm", {}).get("concurrency", 30))
    set_rpm_limit(cfg.get("llm", {}).get("rpm", 0))

    workspace = os.path.abspath(args.workspace)
    trajectory_path = os.path.abspath(args.trajectory_file)
    skill_path = os.path.abspath(args.skill_file)
    results_dir = Path(os.path.abspath(args.results_dir or os.path.join(workspace, "proposal_results")))
    out_path = Path(os.path.abspath(args.output)) if args.output else results_dir / "proposal_summary.json"
    if results_dir.is_symlink() or (results_dir.exists() and (not results_dir.is_dir() or any(results_dir.iterdir()))):
        parser.error(f"结果目录不可用或已有内容，未覆盖: {results_dir}；请指定新的 --results-dir")
    if out_path.exists() or out_path.is_symlink():
        parser.error(f"摘要输出已存在，未覆盖: {out_path}")

    print(f"workspace: {workspace}")
    print("\n--- explore → finish ---")
    messages, proposals = run_explorer(
        workspace, opt, args.max_turns, mode=args.mode,
        history_path=args.history_file,
        trajectory_path=trajectory_path,
        skill_path=skill_path,
    )
    summary = json.dumps({"n_proposals": len(proposals), "n_written": len(proposals)}) + "\n"
    summary_in_results = out_path.is_relative_to(results_dir)
    results_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".proposal-", dir=results_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "results"
        staged.mkdir()
        for index, proposal in enumerate(proposals):
            directory = staged / f"p{index}"
            directory.mkdir()
            (directory / "proposal_output.json").write_text(
                json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
        (staged / "proposal_conversation.json").write_text(
            json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        if summary_in_results:
            staged_summary = staged / out_path.relative_to(results_dir)
            staged_summary.parent.mkdir(parents=True, exist_ok=True)
            with staged_summary.open("x", encoding="utf-8") as file:
                file.write(summary)
        staged.rename(results_dir)

    if not summary_in_results:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("x", encoding="utf-8") as file:
            file.write(summary)
    print(f"\n完成: {len(proposals)} proposals → {len(proposals)} written")
    print(f"results: {results_dir}")


if __name__ == "__main__":
    main()
