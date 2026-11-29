import os
import sys
import json
import argparse
from collections import defaultdict
from pathlib import Path

# 复用 spreadsheetbench 的 cell 比较函数 + LibreOffice 重算机制
_SPREADSHEET_EVAL_DIR = str(Path(__file__).resolve().parents[1] / "spreadsheetbench")
if _SPREADSHEET_EVAL_DIR not in sys.path:
    sys.path.insert(0, _SPREADSHEET_EVAL_DIR)
import importlib
_sb_eval = importlib.import_module("evaluation")
compare_workbooks = _sb_eval.compare_workbooks
recalculate_outputs = _sb_eval.recalculate_outputs


def evaluation(opt):
    output_dir = os.path.abspath(opt.output_path)
    dataset_path = os.path.abspath(opt.dataset_path)

    dataset_json = os.path.join(dataset_path, "dataset.json")
    with open(dataset_json, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError(f"{dataset_json}: 需要非空的题目清单")
    expected = {}
    for item in dataset:
        task_id = str(item['id'])
        if task_id in expected:
            raise ValueError(f"{dataset_json}: 重复题目 ID {task_id!r}")
        expected[task_id] = item

    entries = os.listdir(output_dir)
    conv_files = sorted(f for f in entries if f.startswith('conv_') and f.endswith('.jsonl'))
    if len(conv_files) > 1:
        raise ValueError(f"{output_dir}: 有多个推理日志，请在单独目录评测每次运行: {', '.join(conv_files)}")

    results = {}
    if conv_files:
        conv_path = os.path.join(output_dir, conv_files[0])
        print(f"[INFO] 读取推理结果: {conv_path}")
        with open(conv_path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{conv_path}:{line_no}: {exc.msg}") from exc
                task_id = str(item['id'])
                if task_id not in expected:
                    raise ValueError(f"{conv_path}:{line_no}: 未知题目 ID {task_id!r}")
                if task_id in results:
                    raise ValueError(f"{conv_path}:{line_no}: 重复题目 ID {task_id!r}")
                results[task_id] = item
    else:
        print(f"[WARN] 未找到推理日志: {output_dir}，所有题目按缺失预测计分")

    if getattr(opt, 'recalc', False):
        soffice = getattr(opt, 'soffice', None)
        jobs = getattr(opt, 'recalc_jobs', 8)
        subdirs = [os.path.join(output_dir, d) for d in entries
                   if os.path.isdir(os.path.join(output_dir, d))]
        for folder in subdirs or [output_dir]:
            recalculate_outputs(folder, soffice, jobs=jobs)

    # 领域合并映射：将 finance_* 合并为 Fin
    DOMAIN_GROUP = {
        'finance_advanced': 'Fin',
        'finance_intermediate': 'Fin',
        'finance_beginner': 'Fin',
        'hr': 'HR',
        'real_estate': 'RE',
        'sales': 'Sales',
        'supply_chain': 'SC',
    }
    DOMAIN_ORDER = ['Fin', 'HR', 'RE', 'Sales', 'SC']

    # 评测
    eval_results = []
    total_pass = 0
    per_domain = defaultdict(lambda: {'count': 0, 'pass': 0})

    for key, data in expected.items():
        item = results.get(key)
        task_id = data['id']
        record = item if item is not None else {}
        domain = record.get('domain') or data.get('domain', 'unknown')
        answer_position = record.get('answer_position') or data.get('answer_position', '')
        spreadsheet_path = data.get('spreadsheet_path', '')
        status = record.get('status')

        group = DOMAIN_GROUP.get(domain, domain)

        if status != 'ok':
            per_domain[group]['count'] += 1
            eval_results.append({
                'id': task_id,
                'domain': domain,
                'group': group,
                'pass': 0,
                'reason': 'missing prediction record' if item is None else f'status: {status}',
            })
            continue

        # 找 golden answer
        gt_path = os.path.join(dataset_path, spreadsheet_path, 'answer.xlsx')
        # 找推理输出（按领域子文件夹）
        pred_path = os.path.join(output_dir, domain, f'{task_id}_output.xlsx')

        if not os.path.isfile(gt_path):
            per_domain[group]['count'] += 1
            eval_results.append({
                'id': task_id,
                'domain': domain,
                'group': group,
                'pass': 0,
                'reason': 'golden output not found',
            })
            continue

        if not os.path.isfile(pred_path):
            per_domain[group]['count'] += 1
            eval_results.append({
                'id': task_id,
                'domain': domain,
                'group': group,
                'pass': 0,
                'reason': 'prediction output not found',
            })
            continue

        # 比较
        try:
            passed, msg = compare_workbooks(gt_path, pred_path, 'Sheet-Level Manipulation', answer_position)
        except Exception as e:
            passed = False
            msg = str(e)[:200]

        per_domain[group]['count'] += 1
        if passed:
            per_domain[group]['pass'] += 1
            total_pass += 1

        eval_results.append({
            'id': task_id,
            'domain': domain,
            'group': group,
            'pass': int(passed),
            'reason': msg if not passed else '',
        })

    n = len(expected)

    # 轮次统计
    pass_turns = []
    fail_turns = []
    for er in eval_results:
        item = results.get(str(er['id']))
        if item is None:
            continue
        conv = item.get('conversation', [])
        turns = sum(1 for m in conv if isinstance(m, dict) and m.get('role') == 'tool') if conv else 0
        if er.get('pass'):
            pass_turns.append(turns)
        else:
            fail_turns.append(turns)
    all_turns = pass_turns + fail_turns
    avg_pass_turns = sum(pass_turns) / len(pass_turns) if pass_turns else 0
    avg_fail_turns = sum(fail_turns) / len(fail_turns) if fail_turns else 0
    avg_all_turns = sum(all_turns) / len(all_turns) if all_turns else 0

    output_name = os.path.basename(output_dir.rstrip('/'))
    print(f"\n{'='*60}")
    print(f"Domain-Spreadsheet 评测完成: (output={output_name})")
    print(f"  总题数: {n}")
    print(f"  缺失预测记录: {n - len(results)}")
    print(f"  Overall Pass@1: {total_pass}/{n} ({100*total_pass/n:.2f}%)")
    print(f"  Avg turns: pass={avg_pass_turns:.1f} | fail={avg_fail_turns:.1f} | all={avg_all_turns:.1f}")
    print(f"  {'-'*56}")
    print(f"  按领域分类:")
    for group in DOMAIN_ORDER:
        stats = per_domain.get(group)
        if not stats or stats['count'] == 0:
            continue
        c = stats['count']
        print(f"    {group:6s} ({c:3d} 题): {stats['pass']}/{c} ({100*stats['pass']/c:.2f}%)")
    print(f"{'='*60}")

    # 保存
    per_domain_summary = {}
    for group in DOMAIN_ORDER:
        stats = per_domain.get(group)
        if stats and stats['count'] > 0:
            per_domain_summary[group] = {
                'count': stats['count'],
                'pass': stats['pass'],
                'pass_rate': stats['pass'] / stats['count'],
            }

    eval_output = {
        'summary': {
            'total': n,
            'pass_at_1': total_pass / n,
            'per_domain': per_domain_summary,
        },
        'details': eval_results,
    }

    eval_output_path = os.path.join(output_dir, 'eval_results.json')
    with open(eval_output_path, 'w', encoding='utf-8') as f:
        json.dump(eval_output, f, ensure_ascii=False, indent=2)
    print(f"  结果已保存: {eval_output_path}")


def parse_option():
    parser = argparse.ArgumentParser("Domain-Spreadsheet 评测")
    parser.add_argument('--output_path', type=str, required=True,
                        help='推理输出目录路径')
    parser.add_argument('--dataset_path', '--dataset-path', required=True,
                        help='包含 dataset.json 的数据目录')
    parser.add_argument('--recalc', action='store_true',
                        help='评测前用 LibreOffice 重算公式（默认不重算）')
    parser.add_argument('--soffice', type=str, default=None,
                        help='用于公式重算的 LibreOffice 可执行文件路径（默认从运行环境查找）')
    parser.add_argument('--recalc-jobs', type=int, default=8,
                        help='LibreOffice 公式重算的并行 worker 数 (默认: 8)')
    return parser.parse_args()


if __name__ == "__main__":
    opt = parse_option()
    try:
        evaluation(opt)
    except (OSError, ValueError) as exc:
        raise SystemExit(f'[ERROR] {exc}') from None
