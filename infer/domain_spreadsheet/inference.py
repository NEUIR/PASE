import os
import json
import argparse
import shutil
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
from vllm_api import get_llm_response, set_llm_concurrency, set_rpm_limit
from tool.exec_bash import EXEC_BASH_SCHEMA, BashExecutor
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

def _resolve_input_path(data, dataset_path):
    spreadsheet_rel = data['spreadsheet_path']
    spreadsheet_dir = os.path.join(dataset_path, spreadsheet_rel)
    input_file = os.path.join(spreadsheet_dir, "input.xlsx")
    if os.path.isfile(input_file):
        return input_file
    return None


# ─── 核心推理 ──────────────────────────────────────────────────────────────

def _process_one(data, dataset_path, workspace_root, opt):
    try:
        orig_input_path = _resolve_input_path(data, dataset_path)
        if orig_input_path is None:
            return {
                'id': data['id'],
                'domain': data.get('domain', ''),
                'instruction_type': data['instruction_type'],
                'conversation': '',
                'solution': '',
                'status': 'skip_no_input',
            }

        input_file = "input.xlsx"
        output_file = "output.xlsx"   # 统一约定；收集时改名回 {id}_output.xlsx

        case_work_dir = os.path.join(workspace_root, data['id'])
        os.makedirs(case_work_dir, exist_ok=True)

        shutil.copy2(orig_input_path, os.path.join(case_work_dir, input_file))
        # skill 目录里除 SKILL.md 外的文件（references/*.md 等）同步到工作目录。
        # SKILL.md 已整体注入 prompt，里面引用的是**相对路径**；execute_bash_command 的 cwd 就是
        # 工作目录（tool/exec_bash.py:101），拷过来模型才能自己 open() 读到 —— 即上游
        # cli_skill_preloaded_agent 的渐进式披露。prompt 不做任何改动。
        # skill 目录只有 SKILL.md 时本段不产生任何文件（严格空操作）。
        _sk = getattr(opt, "skill_dir", "")
        if _sk and os.path.isdir(_sk):
            for _r, _ds, _fs in os.walk(_sk):
                _ds[:] = [d for d in _ds if d != "__pycache__" and not d.startswith(".")]
                for _f in _fs:
                    if _f == "SKILL.md" or _f.startswith("."):
                        continue
                    _rel = os.path.relpath(os.path.join(_r, _f), _sk)
                    _dst = os.path.join(case_work_dir, _rel)
                    os.makedirs(os.path.dirname(_dst), exist_ok=True)
                    shutil.copy2(os.path.join(_r, _f), _dst)

        return _process_tool_call(
            data, opt, case_work_dir, input_file, output_file
        )

    except Exception as e:
        return {
            'id': data['id'],
            'domain': data.get('domain', ''),
            'instruction_type': data['instruction_type'],
            'conversation': '',
            'solution': '',
            'status': f'error: {str(e)[:200]}',
        }


def _process_tool_call(data, opt, case_work_dir, input_filename, output_file):
    """ReAct agent loop: python tool."""

    prompt = PROMPT_SKILL_TOOLCALL_FORMAT.format_map({
        'instruction': data['instruction'],
        'spreadsheet_path': input_filename,
        'answer_position': data['answer_position'],
        'max_turn_num': opt.max_turn_num,
        'output_path': output_file,
        'skill': opt.skill_content,
    })

    messages = [{"role": "user", "content": prompt}]
    tools_schema = [EXEC_BASH_SCHEMA]
    last_command = ""

    executor = BashExecutor(
        work_dir=os.path.abspath(case_work_dir),
        timeout=opt.bash_timeout,
    )

    try:
        for turn in range(opt.max_turn_num):
            msg = get_llm_response(messages, opt, tools=tools_schema)
            if msg is None:
                break

            if not msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content or ""})
                break

            assistant_msg = {"role": "assistant", "content": msg.content or ""}
            tool_calls_data = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}
                tool_calls_data.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    "_parsed_args": args,
                })
            assistant_msg["tool_calls"] = [
                {k: v for k, v in tc.items() if not k.startswith("_")}
                for tc in tool_calls_data
            ]
            messages.append(assistant_msg)

            for tc_data in tool_calls_data:
                name = tc_data["function"]["name"]
                args = tc_data["_parsed_args"]

                if name in ("execute_bash_command", "execute_bash"):
                    code = args.get("command", "")
                    last_command = code
                    try:
                        result = executor.execute(code)
                    except Exception as e:
                        result = f"<returncode>-1</returncode>\n<output>Error: {e}</output>"
                else:
                    result = f"<returncode>-1</returncode>\n<output>Unknown tool: {name}</output>"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_data["id"],
                    "content": result,
                })
    finally:
        executor.close()

    conv_log = [m if isinstance(m, dict) else str(m) for m in messages]
    return {
        'id': data['id'],
        'domain': data.get('domain', ''),
        'instruction_type': data['instruction_type'],
        'conversation': conv_log,
        'solution': last_command,
        'status': 'ok',
    }


# ─── 主流程 ────────────────────────────────────────────────────────────────

def _load_done_ids(log_path):
    """读取已有 conv jsonl，返回已完成的 id 集合，供 --resume 跳过。
    最后一行若因进程被杀而截断，会被静默跳过（该题重跑）。"""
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
            done.add(str(rec.get('id')))
    return done


def gen_solution(opt):
    dataset_path = os.path.abspath(opt.dataset_path)
    bench_root = getattr(opt, "bench_root", None) or str(Path(__file__).resolve().parents[2])
    dataset_json = os.path.join(dataset_path, "dataset.json")
    with open(dataset_json, 'r', encoding='utf-8') as fp:
        dataset = json.load(fp)

    resume = bool(getattr(opt, 'resume', False))

    output_root = os.path.join(bench_root, "output", "domain_spreadsheet", opt.dataset)
    os.makedirs(output_root, exist_ok=True)
    output_file_path = os.path.join(output_root, f'{opt.skill_name}_{opt.model}')
    log_path = os.path.join(output_file_path, f'conv_{opt.skill_name}_{opt.model}.jsonl')
    # --resume 且已有 conv jsonl 时：保留输出目录/工作区，跳过已完成题目
    resuming = resume and os.path.isfile(log_path)
    if resuming:
        print(f"[INFO] --resume: 保留已有输出目录 {output_file_path}")
    elif os.path.exists(output_file_path):
        shutil.rmtree(output_file_path)
        print(f"[INFO] 已清空旧输出目录: {output_file_path}")
    eval_file = os.path.join(output_root, f'eval_{opt.skill_name}_{opt.model}.json')
    if os.path.exists(eval_file):
        os.remove(eval_file)
        print(f"[INFO] 已删除旧评估结果: {eval_file}")
    os.makedirs(output_file_path, exist_ok=True)

    workspace_root = os.path.join(bench_root, "tmp", f"workspace_{opt.model}")
    if resuming:
        print(f"[INFO] --resume: 保留已有工作目录 {workspace_root}")
    elif os.path.exists(workspace_root):
        shutil.rmtree(workspace_root)
        print(f"[INFO] 已清空旧工作目录: {workspace_root}")
    os.makedirs(workspace_root, exist_ok=True)

    n_prev = 0
    if resuming:
        done = _load_done_ids(log_path)
        n_prev = len(done)
        if done:
            n_total = len(dataset)
            dataset = [d for d in dataset if str(d['id']) not in done]
            print(f"[INFO] --resume: 已完成 {n_prev} 题，本次待跑 {len(dataset)}/{n_total}")
    else:
        open(log_path, 'w').close()  # truncate old results
    write_lock = threading.Lock()

    if not dataset:
        print(f"[INFO] 无待跑题目，跳过推理（结果保留在 {log_path}）")
        return

    concurrency = opt.concurrency_exec
    set_llm_concurrency(opt.concurrency)
    set_rpm_limit(getattr(opt, 'rpm', 0))
    print(f"\n{'='*60}")
    print(f"Domain-Spreadsheet 推理 (subprocess mode)")
    print(f"  模型: {opt.model}")
    print(f"  题数: {len(dataset)}")
    print(f"  执行并发: {concurrency} | LLM 并发: {opt.concurrency} | RPM: {getattr(opt, 'rpm', 0) or '不限'}")
    print(f"  最大轮数: {opt.max_turn_num}")
    print(f"  Python 超时: {opt.bash_timeout}s")
    print(f"{'='*60}\n")

    passed = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_process_one, data, dataset_path, workspace_root, opt): data
            for data in dataset
        }

        pbar = tqdm(total=len(dataset), desc="推理进度", unit="题",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

        for future in as_completed(futures):
            result = future.result()

            with write_lock:
                with open(log_path, 'a', encoding='utf-8') as fp:
                    fp.write(json.dumps(result, ensure_ascii=False) + '\n')

                if result['status'] == 'ok':
                    passed += 1
                    case_work_dir = os.path.join(workspace_root, result['id'])
                    out_xlsx = os.path.join(case_work_dir, "output.xlsx")
                    if os.path.isfile(out_xlsx):
                        domain_subdir = os.path.join(
                            output_file_path, result.get('domain', ''))
                        os.makedirs(domain_subdir, exist_ok=True)
                        # 改回评估器期待的命名 {id}_output.xlsx
                        shutil.copy2(out_xlsx, os.path.join(
                            domain_subdir, f"{result['id']}_output.xlsx"))
                else:
                    errors += 1

                pbar.set_postfix_str(f"ok={passed} err={errors}")
                pbar.update(1)

    pbar.close()
    _prev = f", 续跑前已有={n_prev}" if resuming else ""
    print(f"\n推理完成: 本次成功={passed}, 本次失败={errors}{_prev}, 结果保存在 {log_path}")


# ─── 入口 ────────────────────────────────────────────────────────────────────

def parse_option():
    parser = argparse.ArgumentParser("Domain-Spreadsheet 推理")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')

    pre_args, _ = parser.parse_known_args()
    config = _load_config(pre_args.config)
    llm_cfg = config.get("llm", {})

    parser.add_argument('--dataset', default='run', help='输出目录标签')
    parser.add_argument('--dataset_path', '--dataset-path', required=True,
                        help='包含 dataset.json 的数据目录')
    parser.add_argument('--max_turn_num', type=int, default=config.get("max_turns", 30), help='最大对话轮数（默认读 config.yaml 的 max_turns）')
    parser.add_argument('--enable_thinking', type=lambda x: x.lower() == 'true',
                        default=llm_cfg.get("enable_thinking"),
                        help='是否启用思考模式（默认读 config.yaml）')
    parser.add_argument('--skill', type=str, default='',
                        help='Skill 目录（含 SKILL.md），可选；不传则 skill_name=base、不注入 skill')
    parser.add_argument('--bash_timeout', type=int, default=120,
                        help='单条 Python 命令超时时间（秒，默认 120）')
    parser.add_argument('--resume', action='store_true',
                        help='断点续跑：保留已有输出目录与工作区，跳过 conv jsonl 中已完成的题目')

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
        print("错误: 未在 config.yaml 中配置 llm.model")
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
        skill_md = skill_path / 'SKILL.md'
        if skill_md.is_file():
            opt.skill_content = skill_md.read_text(encoding='utf-8').strip()
            print(f"[INFO] 注入 SKILL.md ({len(opt.skill_content)} chars)")
        else:
            print(f"[WARN] skill 目录中未找到 SKILL.md: {skill_md}")

    print(f"[INFO] skill: {getattr(opt, 'skill_dir', '')}")
    return opt


if __name__ == '__main__':
    gen_solution(parse_option())
