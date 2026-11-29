import sys
import argparse
import re
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vllm_api import get_llm_response, Opt


# ─── Prompt ─────────────────────────────────────────────────────────────────

SKILL_GEN_PROMPT = """You are an expert in spreadsheet manipulation. Write a skill guide (Markdown) for an AI agent that solves Excel/xlsx tasks using Python (openpyxl and pandas). Be specific and practical."""


def sanitize_model_name(model: str) -> str:
    """将模型名转为合法目录名。"""
    name = re.sub(r'[^\w\-.]', '_', model)
    name = re.sub(r'_+', '_', name).strip('_')
    return name


def load_config(config_file: str = None) -> dict:
    bench_root = Path(__file__).resolve().parents[2]
    if config_file:
        config_path = Path(config_file)
        if not config_path.is_absolute():
            config_path = bench_root / config_file
    else:
        config_path = bench_root / "config.yaml"
    if config_path.exists():
        import yaml
        return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    else:
        print(f"[ERROR] 配置文件不存在: {config_path}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser("LLM Skill Generator for SpreadsheetBench")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认: skill/spreadsheetbench/llm_skill_{model}）')
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    llm_cfg = config.get("llm", {})
    opt = Opt(llm_cfg)
    model_name = sanitize_model_name(opt.model)

    print(f"[INFO] 模型: {opt.model}")
    print("[INFO] 正在调用 LLM 生成 skill 文档 ...")

    # 调用 LLM
    messages = [{"role": "user", "content": SKILL_GEN_PROMPT}]
    msg = get_llm_response(messages, opt)

    if not msg or not msg.content:
        print("[ERROR] LLM 返回空内容")
        sys.exit(1)

    skill_content = msg.content.strip()
    print(f"[INFO] 生成完成，文档长度: {len(skill_content)} 字符")

    # 确定输出目录
    bench_root = Path(__file__).resolve().parents[2]
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = bench_root / "skill" / "spreadsheetbench" / f"llm_skill_{model_name}"

    output_dir.mkdir(parents=True, exist_ok=True)

    # 写入 SKILL.md（推理侧 --skill 只读这个文件）
    md_path = output_dir / "SKILL.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(skill_content + '\n')

    print(f"[INFO] 已保存:")
    print(f"  SKILL.md:    {md_path}")
    print("推理时用 --skill 指向生成目录，并通过 --dataset-path 指定数据目录。")


if __name__ == '__main__':
    main()
