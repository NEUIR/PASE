import os
import json
import argparse
import shutil
import threading
from tqdm import tqdm
from openpyxl import load_workbook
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
from infer.wikitq.prompt_format import ANSWER_CELL, PROMPT_WIKITQ_TOOLCALL_FORMAT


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


# ─── 数据集加载 ──────────────────────────────────────────────────────────────

def _load_wikitq(dataset_path, manifest):
    """从 JSONL 或 TSV 清单加载 WikiTQ 题目。"""
    source = Path(manifest)
    suffix = source.suffix.lower()
    if suffix not in {".jsonl", ".tsv"}:
        raise ValueError(f"{source}: 题目清单必须为 .jsonl 或 .tsv")

    dataset = []
    with source.open(encoding="utf-8") as f:
        if suffix == ".jsonl":
            dataset = [json.loads(line) for line in f if line.strip()]
        else:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                qid, question, table_csv_path, answer_str = parts[:4]
                dataset.append({
                    "id": qid,
                    "question": question,
                    "table_csv_path": table_csv_path,
                    "answers": answer_str.split("|"),
                })

    for item in dataset:
        csv_rel = item["table_csv_path"]
        if csv_rel.startswith("csv/"):
            csv_rel = csv_rel[len("csv/"):]
        xlsx_rel = os.path.splitext(csv_rel)[0] + ".xlsx"
        item["xlsx_path"] = os.path.join(dataset_path, xlsx_rel)
    print(f"[INFO] 加载数据: {len(dataset)} 条")
    return dataset


# ─── 核心推理 ──────────────────────────────────────────────────────────────

def _process_one(data, workspace_root, opt):
    try:
        qid = data["id"]
        question = data["question"]
        xlsx_path = data["xlsx_path"]

        if not os.path.isfile(xlsx_path):
            return {
                "id": qid,
                "question": question,
                "prediction": "",
                "gold_answers": data["answers"],
                "conversation": "",
                "status": "skip_no_xlsx",
            }

        case_work_dir = os.path.join(workspace_root, qid)
        os.makedirs(case_work_dir, exist_ok=True)

        xlsx_filename = "input.xlsx"
        shutil.copy2(xlsx_path, os.path.join(case_work_dir, xlsx_filename))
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

        table_path = xlsx_filename
        output_file = "output.xlsx"
        # infer_tool 模式不清空工作目录，先删掉上次遗留的输出，避免读到旧答案
        stale_output = os.path.join(case_work_dir, output_file)
        if os.path.exists(stale_output):
            os.remove(stale_output)

        return _process_tool_call(data, opt, case_work_dir, table_path, output_file)

    except Exception as e:
        return {
            "id": data["id"],
            "question": data["question"],
            "prediction": "",
            "gold_answers": data["answers"],
            "conversation": "",
            "status": f"error: {str(e)[:200]}",
        }


def _read_answer(out_xlsx: str, answer_cell: str = ANSWER_CELL):
    """从 output.xlsx 首个 worksheet 读答案单元格，返回 (prediction, status)。

    不做文本兜底：文件缺失 / 单元格为空 / 只写了公式（无缓存值）一律返回空预测，
    交给评估判错；status 只用于区分失败模式，便于排查。
    """
    if not os.path.isfile(out_xlsx):
        return "", "no_output"
    try:
        wb = load_workbook(out_xlsx, data_only=True)
        value = wb.worksheets[0][answer_cell].value
        wb.close()
    except Exception as e:
        return "", f"bad_output: {str(e)[:100]}"
    if value is None:
        # 答案写成公式时 data_only 读不到缓存值，与「压根没写」区分开
        try:
            wb = load_workbook(out_xlsx, data_only=False)
            raw = wb.worksheets[0][answer_cell].value
            wb.close()
        except Exception:
            raw = None
        if isinstance(raw, str) and raw.startswith("="):
            return "", "formula_no_value"
        return "", "empty_answer"
    # Excel 里格内换行可能是 \r\n，统一成 \n（评估侧按换行拆多值）
    return str(value).replace("\r\n", "\n").strip(), "ok"


def _process_tool_call(data, opt, case_work_dir, table_path, output_file):
    """ReAct agent loop: execute_bash_command tool；答案从 output.xlsx 的 A1 读回。"""

    prompt = PROMPT_WIKITQ_TOOLCALL_FORMAT.format_map({
        "question": data["question"],
        "table_path": table_path,
        "answer_position": ANSWER_CELL,
        "output_path": output_file,
        "max_turn_num": opt.max_turn_num,
        "skill": opt.skill_content,
    })

    messages = [{"role": "user", "content": prompt}]
    tools_schema = [EXEC_BASH_SCHEMA]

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

    prediction, status = _read_answer(os.path.join(case_work_dir, output_file))

    conv_log = [m if isinstance(m, dict) else str(m) for m in messages]
    return {
        "id": data["id"],
        "question": data["question"],
        "prediction": prediction,
        "gold_answers": data["answers"],
        "conversation": conv_log,
        "status": status,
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
    dataset = _load_wikitq(opt.dataset_path, opt.manifest)
    bench_root = opt.bench_root
    resume = bool(getattr(opt, 'resume', False))

    output_root = os.path.join(bench_root, "output", "wikitq", opt.dataset)
    os.makedirs(output_root, exist_ok=True)
    output_dir = os.path.join(output_root, f"{opt.skill_name}_{opt.model}")
    log_path = os.path.join(output_dir, f"conv_{opt.skill_name}_{opt.model}.jsonl")
    # --resume 且已有 conv jsonl 时：保留输出目录/工作区，跳过已完成题目
    resuming = resume and os.path.isfile(log_path)
    if resuming:
        print(f"[INFO] --resume: 保留已有输出目录 {output_dir}")
    elif os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        print(f"[INFO] 已清空旧输出目录: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    workspace_root = os.path.join(bench_root, "tmp", f"workspace_wikitq_{opt.model}")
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
    pred_path = os.path.join(output_dir, "predictions.jsonl")
    write_lock = threading.Lock()

    if not dataset:
        print(f"[INFO] 无待跑题目，跳过推理（结果保留在 {log_path}）")
        return

    concurrency = opt.concurrency_exec
    set_llm_concurrency(opt.concurrency)
    set_rpm_limit(getattr(opt, 'rpm', 0))

    print(f"\n{'='*60}")
    print(f"WikiTQ 推理 (subprocess mode)")
    print(f"  模型: {opt.model}")
    print(f"  题目数: {len(dataset)}")
    print(f"  执行并发: {concurrency} | LLM 并发: {opt.concurrency} | RPM: {getattr(opt, 'rpm', 0) or '不限'}")
    print(f"  最大轮数: {opt.max_turn_num}")
    print(f"  Python 超时: {opt.bash_timeout}s")
    print(f"{'='*60}\n")

    passed = 0
    errors = 0
    status_counts = {}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_process_one, data, workspace_root, opt): data
            for data in dataset
        }

        pbar = tqdm(total=len(dataset), desc="推理进度", unit="题",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

        for future in as_completed(futures):
            result = future.result()

            with write_lock:
                with open(log_path, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(result, ensure_ascii=False) + "\n")

                with open(pred_path, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps({
                        "id": result["id"],
                        "prediction": result["prediction"],
                        "gold_answers": result["gold_answers"],
                    }, ensure_ascii=False) + "\n")

                out_xlsx = os.path.join(
                    workspace_root, str(result["id"]), "output.xlsx")
                if os.path.isfile(out_xlsx):
                    shutil.copy2(out_xlsx, os.path.join(
                        output_dir, f"{result['id']}_output.xlsx"))

                key = result["status"].split(":")[0]
                status_counts[key] = status_counts.get(key, 0) + 1
                if result["status"] == "ok":
                    passed += 1
                else:
                    errors += 1

                pbar.set_postfix_str(f"ok={passed} err={errors}")
                pbar.update(1)

    pbar.close()
    _prev = f", 续跑前已有={n_prev}" if resuming else ""
    print(f"\n推理完成: 本次成功={passed}, 本次失败={errors}{_prev}")
    print(f"  状态分布: {status_counts}")
    print(f"  对话日志: {log_path}")
    print(f"  预测结果: {pred_path}")


# ─── 入口 ────────────────────────────────────────────────────────────────────

def parse_option():
    parser = argparse.ArgumentParser("WikiTQ 推理")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--dataset", default="run", help="输出目录标签（默认 run）")
    parser.add_argument("--dataset-path", "--dataset_path", required=True,
                        help="工作簿根目录")
    parser.add_argument("--manifest", required=True,
                        help="JSONL 或 TSV 题目清单路径（相对路径基于当前工作目录）")
    parser.add_argument("--max_turn_num", type=int, help="最大对话轮数")
    parser.add_argument("--enable_thinking", type=lambda x: x.lower() == "true",
                        help="是否启用思考模式")
    parser.add_argument("--skill", type=str, default="",
                        help="Skill 目录（含 SKILL.md）")
    parser.add_argument("--bash_timeout", type=int, default=120,
                        help="单条命令超时时间（秒）")
    parser.add_argument("--resume", action="store_true",
                        help="断点续跑：保留已有输出目录与工作区，跳过 conv jsonl 中已完成的题目")

    opt = parser.parse_args()
    config = _load_config(opt.config)
    llm_cfg = config.get("llm", {})
    if opt.max_turn_num is None:
        max_turns = config.get("max_turns", 30)
        opt.max_turn_num = int(max_turns) if isinstance(max_turns, str) else max_turns
    if opt.enable_thinking is None:
        thinking = llm_cfg.get("enable_thinking")
        opt.enable_thinking = thinking.lower() == "true" if isinstance(thinking, str) else thinking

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
    opt.dataset_path = os.path.abspath(opt.dataset_path)
    opt.manifest = os.path.abspath(opt.manifest)

    opt.skill_name = "base"
    opt.skill_content = ""
    opt.skill_dir = ""
    if opt.skill:
        skill_path = Path(opt.skill)
        if not skill_path.is_absolute():
            skill_path = bench_root / opt.skill
        opt.skill_name = skill_path.name
        opt.skill_dir = str(skill_path)
        skill_md = skill_path / "SKILL.md"
        if skill_md.is_file():
            opt.skill_content = skill_md.read_text(encoding="utf-8").strip()
            print(f"[INFO] 注入 SKILL.md ({len(opt.skill_content)} chars)")
        else:
            print(f"[WARN] skill 目录中未找到 SKILL.md: {skill_md}")

    print(f"[INFO] skill: {getattr(opt, 'skill_dir', '')}")
    return opt


if __name__ == "__main__":
    gen_solution(parse_option())
