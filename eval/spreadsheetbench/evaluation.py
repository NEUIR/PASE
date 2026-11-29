import os
import sys
import json
import datetime
import subprocess
import openpyxl
import argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from openpyxl.styles import PatternFill, Font
from pathlib import Path


OPEN_SPREADSHEET_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "open_spreadsheet.py")


def recalculate_outputs(output_dir, soffice_path, jobs=8):
    """Run open_spreadsheet.py over output_dir so formula values are cached.

    openpyxl with data_only=True only sees formula results that were cached on
    the last save by a real spreadsheet engine. Inference-time writes via
    openpyxl leave those caches empty, which makes value comparison fail. This
    preprocess step opens each xlsx in headless LibreOffice and saves it back.
    """
    if not os.path.isdir(output_dir):
        print(f"[WARN] output_dir not found, skip recalculation: {output_dir}")
        return
    if not os.path.isfile(OPEN_SPREADSHEET_SCRIPT):
        print(f"[WARN] open_spreadsheet.py not found at {OPEN_SPREADSHEET_SCRIPT}, skip recalculation")
        return

    cmd = [
        sys.executable, OPEN_SPREADSHEET_SCRIPT,
        "--dir_path", output_dir,
        "--backend", "libreoffice",
        "--jobs", str(jobs),
    ]
    if soffice_path:
        cmd.extend(["--soffice", soffice_path])

    print(f"[INFO] Recalculating formulas in {output_dir} via LibreOffice ({jobs} workers) ...")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[WARN] open_spreadsheet.py exited with code {e.returncode}; continuing with evaluation")


def datetime_to_float(dt):
    excel_start_date = datetime.datetime(1899, 12, 30)
    delta = dt - excel_start_date
    return delta.days + delta.seconds / 86400.0


def transform_value(v):
    if isinstance(v, (int, float)):
        v = round(float(v), 2)
    elif isinstance(v, datetime.time):
        v = str(v)[:-3]
    elif isinstance(v, datetime.datetime):
        v = round(datetime_to_float(v), 0)
    elif isinstance(v, str):
        try:
            v = round(float(v), 2)
        except ValueError:
            pass
    return v


def compare_cell_value(v1, v2):

    v1 = transform_value(v1)
    v2 = transform_value(v2)
    if (v1 == "" and v2 is None) or (v1 is None and v2 == ""):
        return True
    if (v1 == "" and v2 == "") or (v1 is None and v2 is None):
        return True
    if type(v1) != type(v2):
        # print(type(v1), type(v2))
        return False
    if v1 == v2:
        return True
    else:
        return False


def _get_color_rgb(color) -> str:
    """Extract RGB value from color object, defaulting to '00000000' if not a string."""
    if color and isinstance(color.rgb, str):
        return color.rgb
    return "00000000"


def _compare_colors(color1, color2) -> bool:
    """Compare two colors using only last 6 characters (RGB), ignoring alpha channel."""
    rgb1 = _get_color_rgb(color1)
    rgb2 = _get_color_rgb(color2)
    return rgb1[-6:] == rgb2[-6:]


def compare_fill_color(fill1, fill2) -> bool:
    """Compare fill colors between two cells."""
    return _compare_colors(fill1.fgColor, fill2.fgColor) and _compare_colors(
        fill1.bgColor, fill2.bgColor
    )


def compare_font_color(font_gt, font_proc) -> bool:
    """Compare font colors between two cells."""
    return _compare_colors(font_gt.color, font_proc.color)


def col_num2name(n):
    """ Convert a column number to an Excel column name """
    name = ''
    while n > 0:
        n, remainder = divmod(n - 1, 26)
        name = chr(65 + remainder) + name
    return name


def col_name2num(name):
    """ Convert an Excel column name to a column number """
    num = 0
    for c in name:
        num = num * 26 + (ord(c) - ord('A') + 1)
    return num


def parse_cell_range(range_str):
    """ Parse a range string like 'A1:AB12' """
    start_cell, end_cell = range_str.split(':')
    start_col, start_row = '', ''
    for char in start_cell:
        if char.isdigit():
            start_row += char
        else:
            start_col += char

    end_col, end_row = '', ''
    for char in end_cell:
        if char.isdigit():
            end_row += char
        else:
            end_col += char

    return (col_name2num(start_col), int(start_row)), (col_name2num(end_col), int(end_row))


def generate_cell_names(range_str):
    """ Generate a list of all cell names in the specified range """
    if ':' not in range_str:
        return [range_str]
    (start_col, start_row), (end_col, end_row) = parse_cell_range(range_str)
    columns = [col_num2name(i) for i in range(start_col, end_col + 1)]
    cell_names = [f"{col}{row}" for col in columns for row in range(start_row, end_row + 1)]
    return cell_names


def cell_level_compare(wb_gt, wb_proc, sheet_name, cell_range):
    if sheet_name not in wb_proc:
        return False, "worksheet not found"
    ws_gt = wb_gt[sheet_name]
    ws_proc = wb_proc[sheet_name]

    cell_names = generate_cell_names(cell_range)

    for cell_name in cell_names:
        cell_gt = ws_gt[cell_name]
        cell_proc = ws_proc[cell_name]

        if not compare_cell_value(cell_gt.value, cell_proc.value):
            msg = f"Value difference at cell {cell_gt.coordinate}: ws_gt has {cell_gt.value},\
                    ws_proc has {cell_proc.value}"
            return False, msg

        # if not compare_fill_color(cell_gt.fill, cell_proc.fill):
        #     msg = f"Fill color difference at cell {cell_gt.coordinate}: ws_gt has {cell_gt.fill.fgColor.rgb},\
        #             ws_proc has {cell_proc.fill.fgColor.rgb}"
        #     return False, msg

        # if not compare_font_color(cell_gt.font, cell_proc.font):
        #     # msg = f"Font color difference at cell {cell_gt.coordinate}: ws_gt has {cell_gt.font.color.rgb},\
        #     #        ws_proc has {cell_proc.font.color.rgb}"
        #     msg = f"Font color difference at cell {cell_gt.coordinate}"
        #     return False, msg

    # print("Cell values in the specified range are identical.")
    return True, ""


def compare_workbooks(gt_file, proc_file, instruction_type, answer_position):
    if not os.path.exists(proc_file):
        return False, "File not exist"
    # Open workbooks
    try:
        wb_gt = openpyxl.load_workbook(filename=gt_file, data_only=True)
        wb_proc = openpyxl.load_workbook(filename=proc_file, data_only=True)
    except Exception as e:
        return False, str(e)

    # Initialize report
    result = False
    msg = ""

    sheet_cell_ranges = answer_position.split(',')
    result_list = []
    msg_list = []
    for sheet_cell_range in sheet_cell_ranges:
        if '!' in sheet_cell_range:
            sheet_name, cell_range = sheet_cell_range.split('!')
            sheet_name = sheet_name.lstrip("'").rstrip("'")
        else:
            sheet_name = wb_gt.sheetnames[0]
            cell_range = sheet_cell_range

        # process sheet_name and cell_range
        sheet_name = sheet_name.lstrip("'").rstrip("'")
        cell_range = cell_range.lstrip("'").rstrip("'")

        result, msg = cell_level_compare(wb_gt, wb_proc, sheet_name, cell_range)
        result_list.append(result)
        msg_list.append(msg)

    return all(result_list), ""


def parse_option():
    parser = argparse.ArgumentParser("command line arguments for evaluation.")

    parser.add_argument('--output_path', required=True, help='推理输出目录')
    parser.add_argument('--dataset_path', '--dataset-path', required=True,
        help='包含 dataset.json 的数据目录')
    parser.add_argument('--result-path', default=None,
        help='评测 JSON 保存路径；默认保存在推理输出目录')
    parser.add_argument('--test-cases', type=int, choices=(1, 3),
        help='明确指定每题用例数；不传时按工作簿命名判断')
    parser.add_argument('--soffice', type=str, default=None,
        help='用于公式重算的 LibreOffice 可执行文件路径（默认从运行环境查找）')
    parser.add_argument('--recalc', action='store_true',
        help='评测前用 LibreOffice 重算公式（默认不重算）')
    parser.add_argument('--recalc-jobs', type=int, default=8,
        help='LibreOffice 公式重算的并行 worker 数 (默认: 8)')

    opt = parser.parse_args()

    return opt


def _resolve_test_case_paths(dataset_path, data, test_case_idx):
    n = test_case_idx + 1
    case_id = data['id']
    spreadsheet_rel = data['spreadsheet_path']
    case_dir = os.path.join(dataset_path, spreadsheet_rel)

    gt = os.path.join(case_dir, f"{n}_{case_id}_answer.xlsx")
    proc = os.path.join(case_dir, f"{n}_{case_id}_input.xlsx")
    if os.path.exists(gt):
        return gt, proc

    gt = os.path.join(case_dir, f"{n}_{case_id}_golden.xlsx")
    proc = os.path.join(case_dir, f"{n}_{case_id}_init.xlsx")
    if os.path.exists(gt):
        return gt, proc

    if test_case_idx == 0:
        gt = os.path.join(case_dir, "golden.xlsx")
        proc = os.path.join(case_dir, "initial.xlsx")
        if os.path.exists(gt):
            return gt, proc

    # 尝试 output 命名（推理后的输出文件）
    proc = os.path.join(case_dir, f"{n}_{case_id}_output.xlsx")
    gt_candidate = os.path.join(case_dir, f"{n}_{case_id}_answer.xlsx")
    if os.path.exists(gt_candidate):
        return gt_candidate, proc
    gt_candidate = os.path.join(case_dir, f"{n}_{case_id}_golden.xlsx")
    if os.path.exists(gt_candidate):
        return gt_candidate, proc

    return None, None


def _detect_num_test_cases(dataset_path, data):
    folder = Path(dataset_path) / data['spreadsheet_path']
    task_id = data['id']
    multi_case = any((folder / f'{n}_{task_id}_{suffix}.xlsx').is_file()
                     for n in (1, 2, 3) for suffix in ('answer', 'input'))
    single_case = any((folder / filename).is_file() for filename in (
        f'1_{task_id}_golden.xlsx', f'1_{task_id}_init.xlsx', 'golden.xlsx', 'initial.xlsx',
    ))
    if multi_case == single_case:
        raise ValueError(f"{folder}: 无法确定题目 {task_id!r} 的用例数，请指定 --test-cases 1 或 3")
    return 3 if multi_case else 1


def evaluation(opt):
    dataset_path = os.path.abspath(opt.dataset_path)
    dataset_json = Path(dataset_path) / 'dataset.json'
    with dataset_json.open(encoding='utf-8') as fp:
        dataset = json.load(fp)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError(f"{dataset_json}: 需要非空的题目清单")

    tasks = []
    seen = set()
    for data in dataset:
        task_id = str(data['id'])
        if task_id in seen:
            raise ValueError(f"{dataset_json}: 重复题目 ID {task_id!r}")
        seen.add(task_id)
        num_test_cases = getattr(opt, 'test_cases', None) or _detect_num_test_cases(dataset_path, data)
        gold_paths = []
        for idx in range(num_test_cases):
            gt_path, _ = _resolve_test_case_paths(dataset_path, data, idx)
            if gt_path is None or not os.path.isfile(gt_path):
                folder = Path(dataset_path) / data['spreadsheet_path']
                raise ValueError(f"{folder}: 题目 {task_id!r} 缺少用例 {idx + 1} 的标准答案工作簿")
            gold_paths.append(gt_path)
        tasks.append((data, gold_paths))

    # 推理输出目录
    output_dir = os.path.abspath(opt.output_path)
    output_name = os.path.basename(output_dir.rstrip('/'))

    # 评测前先用 LibreOffice 重算公式，确保 openpyxl(data_only=True) 能读到缓存值
    if getattr(opt, 'recalc', False):
        recalculate_outputs(
            output_dir,
            getattr(opt, 'soffice', None),
            jobs=getattr(opt, 'recalc_jobs', 8),
        )

    eval_results = []
    total_hard = 0
    total_soft = 0.0
    per_type = defaultdict(lambda: {'count': 0, 'hard': 0, 'soft': 0.0})
    for data, gold_paths in tqdm(tasks):
        test_case_results = []

        for n, gt_path in enumerate(gold_paths, 1):
            output_file = f"{n}_{data['id']}_output.xlsx"
            proc_path = os.path.join(output_dir, output_file)

            if not os.path.isfile(proc_path):
                result = False
            else:
                try:
                    result, _ = compare_workbooks(gt_path, proc_path, data['instruction_type'], data['answer_position'])
                except Exception:
                    result = False

            test_case_results.append(int(result))

        soft_restriction = test_case_results.count(1) / len(test_case_results)
        hard_restriction = 0 if 0 in test_case_results else 1
        total_hard += hard_restriction
        total_soft += soft_restriction

        itype = data.get('instruction_type', 'Unknown')
        per_type[itype]['count'] += 1
        per_type[itype]['hard'] += hard_restriction
        per_type[itype]['soft'] += soft_restriction

        eval_results.append({
            'id': data['id'],
            'instruction_type': data['instruction_type'],
            'test_case_results': test_case_results,
            'soft_restriction': soft_restriction,
            'hard_restriction': hard_restriction,
        })

    # 轮次统计（从 conv jsonl 读取）
    conv_files = [f for f in os.listdir(output_dir) if f.startswith('conv_') and f.endswith('.jsonl')]
    pass_turns = []
    fail_turns = []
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
        for er in eval_results:
            row = conv_by_id.get(str(er['id']), {})
            conv = row.get('conversation', [])
            turns = sum(1 for m in conv if isinstance(m, dict) and m.get('role') == 'tool') if conv else 0
            if er['hard_restriction']:
                pass_turns.append(turns)
            else:
                fail_turns.append(turns)
    all_turns = pass_turns + fail_turns
    avg_pass_turns = sum(pass_turns) / len(pass_turns) if pass_turns else 0
    avg_fail_turns = sum(fail_turns) / len(fail_turns) if fail_turns else 0
    avg_all_turns = sum(all_turns) / len(all_turns) if all_turns else 0

    # 汇总
    n = len(eval_results)
    print(f"\n{'='*60}")
    print(f"评测完成: (output={output_name})")
    print(f"  总题数: {n}")
    print(f"  Hard accuracy (全对才算pass): {total_hard}/{n} ({100*total_hard/n:.2f}%)")
    print(f"  Soft accuracy (通过比例):      {total_soft/n:.4f}")
    print(f"  Avg turns: pass={avg_pass_turns:.1f} | fail={avg_fail_turns:.1f} | all={avg_all_turns:.1f}")
    print(f"  {'-'*56}")
    print(f"  分类型精度 (instruction_type):")
    for itype in sorted(per_type.keys()):
        stats = per_type[itype]
        c = stats['count']
        if c == 0:
            continue
        print(f"    {itype} ({c} 题):")
        print(f"      Hard: {stats['hard']}/{c} ({100*stats['hard']/c:.2f}%)")
        print(f"      Soft: {stats['soft']/c:.4f}")
    print(f"{'='*60}")

    eval_output_path = Path(getattr(opt, 'result_path', None) or Path(output_dir) / f'eval_{output_name}.json')
    eval_output_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_output_path.open('w', encoding='utf-8') as fp:
        json.dump(eval_results, fp, indent=4)
    print(f"  结果已保存: {eval_output_path}")


if __name__ == "__main__":
    opt = parse_option()
    try:
        evaluation(opt)
    except (OSError, ValueError) as exc:
        raise SystemExit(f'[ERROR] {exc}') from None
