import os
import json
import argparse
import shutil
import tempfile
import threading
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import sys
_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from vllm_api import set_llm_concurrency, set_rpm_limit
from tool.exec_bash import EXEC_BASH_SCHEMA, BashExecutor
from tool.agent_loop import agent_loop
from prompt_format import PROMPT_SKILL_TOOLCALL_FORMAT


# ─── 配置加载 ───────────────────────────────────────────────────────────

def _load_config(config_file: str = None) -> dict:
    bench_root = Path(__file__).resolve().parents[2]
    if config_file:
        config_path = Path(config_file)
        if not config_path.is_absolute():
            config_path = bench_root / config_file
    else:
        config_path = bench_root / "config.yaml"
    if config_path.exists():
        text = config_path.read_text(encoding="utf-8")
        try:
            import yaml
            return yaml.safe_load(text) or {}
        except ImportError:
            return json.loads(text)
    else:
        print(f"[ERROR] 配置文件不存在: {config_path}")
        sys.exit(1)


# ─── 路径辅助 ──────────────────────────────────────────────────────────────

def _resolve_input_path(data, dataset_path, test_case_idx=1):
    spreadsheet_rel = data['spreadsheet_path']
    case_id = data['id']
    spreadsheet_dir = os.path.join(dataset_path, spreadsheet_rel)

    input_file = None
    for candidate in [
        f"{test_case_idx}_{case_id}_input.xlsx",
        f"{test_case_idx}_{case_id}_init.xlsx",
    ]:
        p = os.path.join(spreadsheet_dir, candidate)
        if os.path.isfile(p):
            input_file = candidate
            break

    if input_file is None and os.path.isdir(spreadsheet_dir):
        for f in sorted(os.listdir(spreadsheet_dir)):
            if f.startswith(f"{test_case_idx}_") and (f.endswith("_input.xlsx") or f.endswith("_init.xlsx")):
                input_file = f
                break

    if input_file is None:
        return None
    return os.path.join(spreadsheet_dir, input_file)


def _detect_test_cases(data, dataset_path):
    available = []
    for idx in range(1, 4):
        local = _resolve_input_path(data, dataset_path, test_case_idx=idx)
        if local is not None:
            available.append(idx)
    return available if available else [1]


# ─── 核心推理 ──────────────────────────────────────────────────────────────

def _process_one(data, dataset_path, workspace_root, opt, test_case_idx=1):
    try:
        orig_input_path = _resolve_input_path(data, dataset_path, test_case_idx)
        if orig_input_path is None:
            return {
                'id': data['id'],
                'test_case': test_case_idx,
                'instruction_type': data['instruction_type'],
                'conversation': '',
                'status': 'skip_no_input',
            }

        # 统一输入文件名: 模型永远只看到 input.xlsx，输出约定 output.xlsx，
        # 收集时再由代码改名回 {n}_{id}_output.xlsx 供评估器使用
        input_file = "input.xlsx"
        output_file = "output.xlsx"

        case_work_dir = os.path.join(workspace_root, f"{data['id']}_{test_case_idx}")
        os.makedirs(case_work_dir)

        shutil.copy2(orig_input_path, os.path.join(case_work_dir, input_file))
        # skill 目录中的 Markdown 文件和 program.py 等资源同步到工作目录，
        # 供 bash 命令按相对路径读取或执行。
        _sk = getattr(opt, "skill_dir", "")
        if _sk and os.path.isdir(_sk):
            for _r, _ds, _fs in os.walk(_sk):
                _ds[:] = [d for d in _ds if d != "__pycache__" and not d.startswith(".")]
                for _f in _fs:
                    if _f.startswith("."):
                        continue
                    _rel = os.path.relpath(os.path.join(_r, _f), _sk)
                    if _rel in {input_file, output_file}:
                        continue
                    _dst = os.path.join(case_work_dir, _rel)
                    os.makedirs(os.path.dirname(_dst), exist_ok=True)
                    shutil.copy2(os.path.join(_r, _f), _dst)

        return _process_tool_call(
            data, opt, case_work_dir, input_file, output_file, test_case_idx
        )

    except Exception as e:
        return {
            'id': data['id'],
            'test_case': test_case_idx,
            'instruction_type': data['instruction_type'],
            'conversation': '',
            'status': f'error: {str(e)[:200]}',
        }


def _process_tool_call(data, opt, case_work_dir, input_filename,
                       output_file, test_case_idx):
    """ReAct agent loop: ordinary bash tool."""

    prompt = PROMPT_SKILL_TOOLCALL_FORMAT.format_map({
        'instruction': data['instruction'],
        'spreadsheet_path': input_filename,
        'answer_position': data['answer_position'],
        'max_turn_num': opt.max_turn_num,
        'output_path': output_file,
        'skill': opt.skill_content,
    })

    messages = [{"role": "user", "content": prompt}]

    executor = BashExecutor(
        work_dir=os.path.abspath(case_work_dir),
        timeout=opt.bash_timeout,
    )

    try:
        # obs_limit=6000: 超长执行观察头尾各留 3000，尾部通常含报错堆栈
        agent_loop(
            messages, opt, executor, opt.max_turn_num,
            tools=[EXEC_BASH_SCHEMA],
            tool_names=("execute_bash_command",),
            obs_limit=6000,
        )
    finally:
        executor.close()

    conv_log = [m if isinstance(m, dict) else str(m) for m in messages]
    return {
        'id': data['id'],
        'test_case': test_case_idx,
        'instruction_type': data['instruction_type'],
        'conversation': conv_log,
        'status': 'ok' if os.path.isfile(os.path.join(case_work_dir, output_file)) else 'no_output',
    }


# ─── 主流程 ────────────────────────────────────────────────────────────────

def _load_done_keys(log_path):
    done = set()
    with open(log_path, 'r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((str(rec.get('id')), rec.get('test_case')))
    return done


def gen_solution(opt):
    dataset_path = os.path.abspath(opt.dataset_path)
    bench_root = getattr(opt, "bench_root", None) or str(Path(__file__).resolve().parents[2])
    dataset_json = os.path.join(dataset_path, "dataset.json")
    with open(dataset_json, 'r', encoding='utf-8') as fp:
        dataset = json.load(fp)

    resume = bool(getattr(opt, 'resume', False))

    output_root = os.path.join(bench_root, "output", "spreadsheetbench", opt.dataset)
    os.makedirs(output_root, exist_ok=True)
    output_file_path = os.path.join(output_root, f'{opt.skill_name}_{opt.model}')
    log_path = os.path.join(output_file_path, f'conv_{opt.skill_name}_{opt.model}.jsonl')
    resuming = resume and os.path.isfile(log_path)
    if resuming:
        print(f"[INFO] --resume: 保留已有输出目录 {output_file_path}")
    else:
        try:
            os.makedirs(output_file_path)
        except FileExistsError:
            raise FileExistsError(
                f"输出目录已存在，未覆盖: {output_file_path}；有推理日志时可用 --resume，"
                "否则请先归档旧目录或换一个 --dataset 输出标签"
            ) from None
    eval_file = os.path.join(output_file_path, f'eval_{opt.skill_name}_{opt.model}.json')

    tasks = []
    for data in dataset:
        for tc_idx in _detect_test_cases(data, dataset_path):
            tasks.append((data, tc_idx))

    n_prev = 0
    if resuming:
        done = _load_done_keys(log_path)
        n_prev = len(done)
        if done:
            n_total = len(tasks)
            tasks = [t for t in tasks if (str(t[0]['id']), t[1]) not in done]
            print(f"[INFO] --resume: 已完成 {n_prev} 个 test case，"
                  f"本次待跑 {len(tasks)}/{n_total}")
    else:
        open(log_path, 'w').close()
    write_lock = threading.Lock()

    if not tasks:
        print(f"[INFO] 无待跑 test case，跳过推理（结果保留在 {log_path}）")
        return

    concurrency = opt.concurrency_exec
    set_llm_concurrency(opt.concurrency)
    set_rpm_limit(getattr(opt, 'rpm', 0))
    print(f"\n{'='*60}")
    print(f"SpreadsheetBench 推理 (subprocess mode)")
    print(f"  模型: {opt.model}")
    print(f"  题数: {len(dataset)}，测试用例数: {len(tasks)}")
    print(f"  执行并发: {concurrency} | LLM 并发: {opt.concurrency} | RPM: {getattr(opt, 'rpm', 0) or '不限'}")
    print(f"  最大轮数: {opt.max_turn_num}")
    print(f"  Python 超时: {opt.bash_timeout}s")
    print(f"{'='*60}\n")

    passed = 0
    errors = 0

    workspace_parent = os.path.join(bench_root, 'tmp')
    os.makedirs(workspace_parent, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix='spreadsheetbench-', dir=workspace_parent) as workspace_root,
          ThreadPoolExecutor(max_workers=concurrency) as pool):
        futures = {
            pool.submit(_process_one, data, dataset_path, workspace_root, opt, tc_idx): (data, tc_idx)
            for data, tc_idx in tasks
        }

        pbar = tqdm(total=len(tasks), desc="推理进度", unit="题",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

        for future in as_completed(futures):
            result = future.result()

            with write_lock:
                if result['status'] == 'ok':
                    case_work_dir = os.path.join(
                        workspace_root, f"{result['id']}_{result['test_case']}")
                    base = f"{result['test_case']}_{result['id']}"
                    out_xlsx = os.path.join(case_work_dir, "output.xlsx")
                    prediction = os.path.join(output_file_path, f"{base}_output.xlsx")
                    with open(out_xlsx, 'rb') as source, open(prediction, 'xb') as destination:
                        shutil.copyfileobj(source, destination)
                    passed += 1
                else:
                    errors += 1

                with open(log_path, 'a', encoding='utf-8') as fp:
                    fp.write(json.dumps(result, ensure_ascii=False) + '\n')

                pbar.set_postfix_str(f"ok={passed} err={errors}")
                pbar.update(1)

    pbar.close()
    if passed and os.path.isfile(eval_file):
        print(f"[WARN] 旧评测结果未改动: {eval_file}；新增预测后请重新评测")
    _prev = f", 续跑前已有={n_prev}" if resuming else ""
    print(f"\n推理完成: 本次成功={passed}, 本次失败={errors}{_prev}, 结果保存在 {log_path}")


# ─── 入口 ────────────────────────────────────────────────────────────────────

def parse_option():
    parser = argparse.ArgumentParser("SpreadsheetBench 推理")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')

    pre_args, _ = parser.parse_known_args()
    config = _load_config(pre_args.config)
    llm_cfg = config.get("llm", {})

    parser.add_argument('--dataset', default='run', help='输出目录标签')
    parser.add_argument('--dataset_path', '--dataset-path', required=True,
                        help='包含 dataset.json 的数据目录')
    parser.add_argument('--max_turn_num', type=int, default=config.get("max_turns", 30),
                        help='最大对话轮数（默认读 config 的 max_turns）')
    parser.add_argument('--enable_thinking', type=lambda x: x.lower() == 'true',
                        default=llm_cfg.get("enable_thinking"),
                        help='是否启用思考模式（默认读 config）')
    parser.add_argument('--skill', type=str, default='',
                        help='Skill 目录（含 SKILL.md），可选；不传则 skill_name=base、不注入 skill')
    parser.add_argument('--bash_timeout', type=int, default=120,
                        help='单条 Python 命令超时时间（秒，默认 120）')
    parser.add_argument('--resume', action='store_true',
                        help='断点续跑：保留已有结果，跳过日志中的 (id, test_case)，待跑用例使用新工作目录')

    opt = parser.parse_args()

    opt.model = llm_cfg.get("model", "")
    opt.api_key = llm_cfg.get("api_key", "EMPTY")
    opt.base_url = llm_cfg.get("base_url", "http://localhost:8019/v1")
    opt.max_tokens = llm_cfg.get("max_tokens", 32768)
    opt.timeout = llm_cfg.get("timeout", 600)
    opt.temperature = llm_cfg.get("temperature", None)
    opt.concurrency = llm_cfg.get("concurrency", 10)
    opt.rpm = llm_cfg.get("rpm", 0)
    opt.concurrency_exec = config.get("exec_concurrency", 10)

    if not opt.model:
        print("错误: 未在配置文件中配置 llm.model")
        exit(1)

    bench_root = Path(__file__).resolve().parents[2]
    opt.bench_root = str(bench_root)
    opt.dataset_path = str(Path(opt.dataset_path).resolve())

    opt.skill_name = 'base'
    opt.skill_content = ''
    opt.skill_dir = ''
    if opt.skill:
        skill_path = Path(opt.skill)
        if not skill_path.is_absolute():
            skill_path = bench_root / opt.skill
        opt.skill_name = skill_path.name
        opt.skill_dir = str(skill_path)
        md_files = sorted(
            p for p in skill_path.rglob("*.md")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(skill_path).parts)
        )
        parts = []
        for md_file in md_files:
            rel = md_file.relative_to(skill_path).as_posix()
            text = md_file.read_text(encoding="utf-8").strip()
            if text:
                parts.append(f"## File: {rel}\n{text}")
        opt.skill_content = "\n\n".join(parts)
        if opt.skill_content:
            print(f"[INFO] 注入 skill Markdown ({len(md_files)} files, {len(opt.skill_content)} chars)")
        else:
            print(f"[WARN] skill 目录中未找到 Markdown 文件: {skill_path}")

    print(f"[INFO] skill: {getattr(opt, 'skill_dir', '')}")
    return opt


if __name__ == '__main__':
    gen_solution(parse_option())
