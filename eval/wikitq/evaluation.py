import os
import json
import re
import argparse
import unicodedata
from pathlib import Path
from math import isnan, isinf


# ─── String Normalization (官方) ─────────────────────────────────────────────

def normalize(x):
    if not isinstance(x, str):
        x = str(x)
    # Remove diacritics
    x = ''.join(c for c in unicodedata.normalize('NFKD', x)
                if unicodedata.category(c) != 'Mn')
    # Normalize quotes and dashes
    x = re.sub(r"[''´`]", "'", x)
    x = re.sub(r'["“”]', '"', x)
    x = re.sub(r'[‐‑‒–—―−]', '-', x)
    while True:
        old_x = x
        # Remove citations
        x = re.sub(r'((?<!^)\[[^\]]*\]|\[\d+\]|[•♦†‡*#+])*$', '', x.strip())
        # Remove details in parenthesis
        x = re.sub(r'(?<!^)( \([^)]*\))*$', '', x.strip())
        # Remove outermost quotation mark
        x = re.sub(r'^"([^"]*)"$', r'\1', x.strip())
        if x == old_x:
            break
    # Remove final '.'
    if x and x[-1] == '.':
        x = x[:-1]
    # Collapse whitespaces and convert to lower case
    x = re.sub(r'\s+', ' ', x).lower().strip()
    return x


# ─── Value Types ─────────────────────────────────────────────────────────────

class Value:
    _normalized = None

    def match(self, other):
        raise NotImplementedError

    @property
    def normalized(self):
        return self._normalized


class StringValue(Value):
    def __init__(self, content):
        self._normalized = normalize(content)
        self._hash = hash(self._normalized)

    def __eq__(self, other):
        return isinstance(other, StringValue) and self.normalized == other.normalized

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f'S[{self.normalized}]'

    def match(self, other):
        return self.normalized == other.normalized


class NumberValue(Value):
    def __init__(self, amount, original_string=None):
        if abs(amount - round(amount)) < 1e-6:
            self._amount = int(round(amount))
        else:
            self._amount = float(amount)
        if not original_string:
            self._normalized = str(self._amount)
        else:
            self._normalized = normalize(original_string)
        self._hash = hash(self._amount)

    @property
    def amount(self):
        return self._amount

    def __eq__(self, other):
        return isinstance(other, NumberValue) and self.amount == other.amount

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f'N({self.amount})[{self.normalized}]'

    def match(self, other):
        if self.normalized == other.normalized:
            return True
        if isinstance(other, NumberValue):
            return abs(self.amount - other.amount) < 1e-6
        return False

    @staticmethod
    def parse(text):
        # 与官方 evaluator 完全一致：仅 int -> float，不做任何去逗号等宽松化。
        # gold 侧 "222,275" 这类格式由 targetCanon（tagged 数据）解决，不在预测侧放水。
        try:
            return int(text)
        except (ValueError, TypeError):
            try:
                amount = float(text)
                assert not isnan(amount) and not isinf(amount)
                return amount
            except (ValueError, TypeError, AssertionError):
                return None


class DateValue(Value):
    def __init__(self, year, month, day, original_string=None):
        self._year = year
        self._month = month
        self._day = day
        if not original_string:
            self._normalized = '{}-{}-{}'.format(
                year if year != -1 else 'xx',
                month if month != -1 else 'xx',
                day if day != -1 else 'xx')
        else:
            self._normalized = normalize(original_string)
        self._hash = hash((self._year, self._month, self._day))

    @property
    def ymd(self):
        return (self._year, self._month, self._day)

    def __eq__(self, other):
        return isinstance(other, DateValue) and self.ymd == other.ymd

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f'D({self._year},{self._month},{self._day})[{self._normalized}]'

    def match(self, other):
        if self.normalized == other.normalized:
            return True
        if isinstance(other, DateValue):
            return self.ymd == other.ymd
        return False

    @staticmethod
    def parse(text):
        try:
            ymd = text.lower().split('-')
            assert len(ymd) == 3
            year = -1 if ymd[0] in ('xx', 'xxxx') else int(ymd[0])
            month = -1 if ymd[1] == 'xx' else int(ymd[1])
            day = -1 if ymd[2] == 'xx' else int(ymd[2])
            assert not (year == month == day == -1)
            assert month == -1 or 1 <= month <= 12
            assert day == -1 or 1 <= day <= 31
            return (year, month, day)
        except (ValueError, AssertionError, IndexError):
            return None


# ─── Value Instantiation ─────────────────────────────────────────────────────

def to_value(original_string, corenlp_value=None):
    if isinstance(original_string, Value):
        return original_string
    if not corenlp_value:
        corenlp_value = original_string
    # Number?
    amount = NumberValue.parse(corenlp_value)
    if amount is not None:
        return NumberValue(amount, original_string)
    # Date?
    ymd = DateValue.parse(corenlp_value)
    if ymd is not None:
        if ymd[1] == ymd[2] == -1:
            return NumberValue(ymd[0], original_string)
        else:
            return DateValue(ymd[0], ymd[1], ymd[2], original_string)
    # String
    return StringValue(original_string)


def to_value_list(original_strings, corenlp_values=None):
    assert isinstance(original_strings, (list, tuple, set))
    if corenlp_values is not None:
        assert len(original_strings) == len(corenlp_values)
        return list(set(to_value(x, y) for x, y in zip(original_strings, corenlp_values)))
    else:
        return list(set(to_value(x) for x in original_strings))


# ─── Denotation Check ────────────────────────────────────────────────────────

def check_denotation(target_values, predicted_values):
    """Return True if the predicted denotation is correct."""
    if len(target_values) != len(predicted_values):
        return False
    for target in target_values:
        if not any(target.match(pred) for pred in predicted_values):
            return False
    return True


# ─── 主评测流程 ──────────────────────────────────────────────────────────────

def load_canonical_targets(canonical_json):
    """读取按题目 ID 索引的原始答案与对应规范值。"""
    if canonical_json is None:
        return {}
    with open(canonical_json, encoding="utf-8") as f:
        targets = json.load(f)
    if not isinstance(targets, dict):
        raise ValueError(f"{canonical_json}: 需要以题目 ID 为键的 JSON 对象")
    for qid, entry in targets.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{canonical_json}: ID {qid!r} 需要 JSON 对象")
        values, canons = entry.get("values"), entry.get("canons")
        if not isinstance(values, list) or not isinstance(canons, list) or len(values) != len(canons):
            raise ValueError(f"{canonical_json}: ID {qid!r} 需要等长的 values 和 canons 数组")
    return targets


def check_prediction(prediction_str, gold_answers, official_entry):
    """官方语义判分一条预测。

    gold 侧：官方管线用 targetCanon 定类型、targetValue 留作字符串匹配
    （to_value_list(original_strings, canon_strings)），完全一致。
    pred 侧严格按官方语义：换行声明多值，逗号属于值内部字符，绝不拆逗号。
    """
    if official_entry:
        target_values = to_value_list(official_entry["values"], official_entry["canons"])
    else:
        target_values = to_value_list(gold_answers)

    s = prediction_str
    m = re.search(r'<result>\s*(.*?)\s*</result>', s, re.DOTALL)
    if m:
        s = m.group(1).strip()

    # official semantics: one value per line; commas are part of a value
    items = [x.strip() for x in s.split('\n') if x.strip()] or [""]
    return check_denotation(target_values, to_value_list(items)), items


def _load_expected_ids(manifest):
    source = Path(manifest)
    suffix = source.suffix.lower()
    if suffix not in {'.jsonl', '.tsv'}:
        raise ValueError(f'{source}: 题目清单必须为 .jsonl 或 .tsv')
    with source.open(encoding='utf-8') as f:
        if suffix == '.jsonl':
            ids = [json.loads(line)['id'] for line in f if line.strip()]
        else:
            next(f, None)
            ids = [fields[0] for line in f if len(fields := line.rstrip('\n').split('\t')) >= 4]

    expected = {}
    for qid in ids:
        key = str(qid)
        if key in expected:
            raise ValueError(f'{source}: 重复题目 ID {key!r}')
        expected[key] = qid
    if not expected:
        raise ValueError(f'{source}: 需要非空的题目清单')
    return expected


def evaluate(predictions_path, manifest, dataset_path=None, canonical_json=None):
    source = Path(manifest)
    if dataset_path is not None and not source.is_absolute():
        source = Path(dataset_path) / source
    expected = _load_expected_ids(os.path.abspath(source))
    canonical_map = load_canonical_targets(canonical_json)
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

            correct, pred_items = check_prediction(prediction_str, gold_answers, canonical_map.get(key))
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

    # 轮次统计（从同目录 conv_*.jsonl 读取）
    pass_turns = []
    fail_turns = []
    conv_files = [f for f in os.listdir(output_dir) if f.startswith('conv_') and f.endswith('.jsonl')]
    if conv_files:
        conv_path = os.path.join(output_dir, conv_files[0])
        conv_by_id = {}
        with open(conv_path, 'r', encoding='utf-8') as cf:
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
            if r['correct']:
                pass_turns.append(turns)
            else:
                fail_turns.append(turns)
    all_turns = pass_turns + fail_turns
    avg_pass_turns = sum(pass_turns) / len(pass_turns) if pass_turns else 0
    avg_fail_turns = sum(fail_turns) / len(fail_turns) if fail_turns else 0
    avg_all_turns = sum(all_turns) / len(all_turns) if all_turns else 0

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
    print(f"WikiTQ Evaluation Results")
    print(f"  Total: {num_total}")
    print(f"  Correct: {num_correct}")
    print(f"  Missing predictions: {len(missing_ids)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Avg turns: pass={avg_pass_turns:.1f} | fail={avg_fail_turns:.1f} | all={avg_all_turns:.1f}")
    print(f"  Results saved to: {eval_output}")
    print(f"{'='*60}\n")

    return summary


# ─── 入口 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser("WikiTQ 评测")
    parser.add_argument("--predictions", type=str, required=True,
                        help="predictions.jsonl 文件路径")
    parser.add_argument("--manifest", required=True, help="推理使用的 JSONL 或 TSV 题目清单路径")
    parser.add_argument("--dataset-path", "--dataset_path",
                        help="相对清单路径的基准目录（可选；未指定时使用当前工作目录）")
    parser.add_argument("--canonical-json",
                        help="可选的规范答案 JSON 路径，按题目 ID 索引等长的 values 和 canons 数组")
    args = parser.parse_args()

    try:
        evaluate(args.predictions, args.manifest, dataset_path=args.dataset_path,
                 canonical_json=args.canonical_json)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
