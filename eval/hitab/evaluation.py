import os
import re
import json
import argparse
import datetime
import unicodedata
from pathlib import Path


# ─── 字符串归一（与官方 WikiTQ normalize 一致） ──────────────────────────────

def normalize(x):
    if not isinstance(x, str):
        x = str(x)
    x = ''.join(c for c in unicodedata.normalize('NFKD', x)
                if unicodedata.category(c) != 'Mn')
    x = re.sub(r"[''´`]", "'", x)
    x = re.sub(r'["""]', '"', x)
    x = re.sub(r'[‐‑‒–—―−]', '-', x)
    while True:
        old_x = x
        x = re.sub(r'((?<!^)\[[^\]]*\]|\[\d+\]|[•♦†‡*#+])*$', '', x.strip())
        x = re.sub(r'(?<!^)( \([^)]*\))*$', '', x.strip())
        x = re.sub(r'^"([^"]*)"$', r'\1', x.strip())
        if x == old_x:
            break
    if x and x[-1] == '.':
        x = x[:-1]
    x = re.sub(r'\s+', ' ', x).lower().strip()
    return x


# ─── 值比较（数值口径 = SpreadsheetBench transform_value 的 round2） ─────────

def datetime_to_float(dt):
    excel_start_date = datetime.datetime(1899, 12, 30)
    delta = dt - excel_start_date
    return delta.days + delta.seconds / 86400.0


def value_key(v):
    """把一个答案值折算成可比较的键：('n', round(x,2)) 或 ('d', excel序列数) 或 ('s', normalize串)。"""
    if isinstance(v, datetime.datetime):
        return ('n', round(datetime_to_float(v), 0))
    if isinstance(v, datetime.time):
        return ('s', normalize(str(v)[:-3]))
    s = str(v).strip()
    try:
        return ('n', round(float(s), 2))
    except (ValueError, TypeError):
        return ('s', normalize(s))


def check_answer(gold_list, pred_list) -> bool:
    """官方集合语义：两侧先按等价键去重（set），再要求长度相等且键集合相等。"""
    gk = {value_key(x) for x in gold_list}
    pk = {value_key(x) for x in pred_list}
    return gk == pk


def extract_prediction(prediction_str):
    """<result> 抽取 + 仅按换行拆多值（逗号属于值内部，不拆）。"""
    s = str(prediction_str)
    m = re.search(r'<result>\s*(.*?)\s*</result>', s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    items = [x.strip() for x in s.split('\n') if x.strip()] or [""]
    return items


# ─── 主评测流程 ──────────────────────────────────────────────────────────────

def _load_expected_ids(manifest):
    source = Path(manifest)
    expected = {}
    with source.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            qid = json.loads(line)['id']
            key = str(qid)
            if key in expected:
                raise ValueError(f'{source}:{line_no}: 重复题目 ID {key!r}')
            expected[key] = qid
    if not expected:
        raise ValueError(f'{source}: 需要非空的题目清单')
    return expected


def evaluate(predictions_path, manifest, dataset_path=None):
    source = Path(manifest)
    if dataset_path is not None and not source.is_absolute():
        source = Path(dataset_path) / source
    expected = _load_expected_ids(os.path.abspath(source))
    results = []
    seen = set()
    num_correct = 0

    with open(predictions_path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            qid = item['id']
            key = str(qid)
            if key not in expected:
                raise ValueError(f'{predictions_path}:{line_no}: 未知题目 ID {key!r}')
            if key in seen:
                raise ValueError(f'{predictions_path}:{line_no}: 重复题目 ID {key!r}')
            seen.add(key)
            prediction_str = item.get("prediction", "")
            gold_answers = item.get("gold_answers", [])

            pred_items = extract_prediction(prediction_str)
            correct = check_answer(list(gold_answers), pred_items)
            num_correct += int(correct)
            results.append({
                "id": qid,
                "correct": correct,
                "prediction": pred_items,
                "gold_answers": gold_answers,
            })

    missing_ids = [qid for key, qid in expected.items() if key not in seen]
    for qid in missing_ids:
        results.append({"id": qid, "correct": False, "prediction": [],
                        "gold_answers": [], "reason": "missing prediction record"})
    num_total = len(expected)
    accuracy = num_correct / num_total
    output_dir = os.path.dirname(os.path.abspath(predictions_path))

    pass_turns, fail_turns = [], []
    conv_files = [x for x in os.listdir(output_dir) if x.startswith('conv_') and x.endswith('.jsonl')]
    if conv_files:
        conv_by_id = {}
        with open(os.path.join(output_dir, conv_files[0]), 'r', encoding='utf-8') as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    conv_by_id[str(row.get('id', ''))] = row
                except json.JSONDecodeError:
                    continue
        for r in results:
            row = conv_by_id.get(str(r['id']), {})
            conv = row.get('conversation', [])
            turns = sum(1 for m in conv if isinstance(m, dict) and m.get('role') == 'tool') if conv else 0
            (pass_turns if r['correct'] else fail_turns).append(turns)
    all_turns = pass_turns + fail_turns
    avg = lambda xs: sum(xs) / len(xs) if xs else 0

    eval_output = os.path.join(output_dir, "eval_results.json")
    summary = {
        "accuracy": round(accuracy, 4),
        "num_correct": num_correct,
        "num_total": num_total,
        "num_missing": len(missing_ids),
        "missing_ids": missing_ids,
        "details": results,
    }
    with open(eval_output, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"HiTab Evaluation Results")
    print(f"  Total: {num_total}")
    print(f"  Correct: {num_correct}")
    print(f"  Missing predictions: {len(missing_ids)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Avg turns: pass={avg(pass_turns):.1f} | fail={avg(fail_turns):.1f} | all={avg(all_turns):.1f}")
    print(f"  Results saved to: {eval_output}")
    print(f"{'='*60}\n")
    return summary


def main():
    parser = argparse.ArgumentParser("HiTab 评测")
    parser.add_argument("--predictions", type=str, required=True,
                        help="predictions.jsonl 文件路径")
    parser.add_argument("--manifest", required=True, help="推理使用的 JSONL 题目清单路径")
    parser.add_argument("--dataset-path", "--dataset_path",
                        help="相对清单路径的基准目录（可选；未指定时使用当前工作目录）")
    args = parser.parse_args()
    try:
        evaluate(args.predictions, args.manifest, dataset_path=args.dataset_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
