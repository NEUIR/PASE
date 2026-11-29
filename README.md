# PASE: Program-Aided Patchable Skill Evolution

[![Paper](https://img.shields.io/badge/Paper-ArXiv-red)](https://arxiv.org/abs/2611.14019)

Source code for our paper :
**PASE: Program-Aided Patchable Skill Evolution** ([arXiv](https://arxiv.org/abs/2611.14019))

If you find this work useful, please cite our paper and give us a shining star 🌟

```bibtex
@article{wang2026pase,
      title={PASE: Program-Aided Patchable Skill Evolution},
      author={Jiahao Wang and Yuqi Xiong and Qing Yang and Zhipeng Xu and Zhenghao Liu and Zulong Chen and Yubin Bao},
      year={2026},
      eprint={2611.14019},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.14019},
}
```

## Overview

[![](/figs/pase-intro.png)](/figs/pase-intro.png)

Agent skills encode reusable knowledge that lets LLM agents solve specialized tasks without touching model parameters, and recent work evolves those skills from execution trajectories. However, existing methods represent skills purely as natural language, intertwining procedural logic with descriptive knowledge, which makes skills hard to patch precisely and to maintain.

**PASE** (Program-Aided Patchable Skill Evolution) is a program-aided framework that iteratively evolves skills by associating each skill with an **executable program**. Reusable procedural workflows are extracted into standalone `program.py` files that the agent can call, while the Markdown skill keeps the strategy and descriptive knowledge. A ReAct-based **proposer** reflects on both successful and failed trajectories, reads current skills/programs and the patch history on demand, and submits exactly one **patch** (`create` / `repair` / `delete`) that may update the skill document, its program, or both. Each patch is applied to a copy of the skill library, evaluated on a held-out validation set, and **accepted only if the validation score improves**, so the skill library evolves monotonically.

[![](/figs/overview.png)](/figs/overview.png)

**Key components**

| Stage | Directory | What it does |
| --- | --- | --- |
| Inference | `infer/` | ReAct executor for SpreadsheetBench, Domain-Spreadsheet, WikiTQ and HiTab; skill (+program) injection, concurrency, `--resume` |
| Evaluation | `eval/` | Official metrics per benchmark (cell-level workbook comparison, denotation accuracy), optional LibreOffice formula recalculation |
| Evolution | `reflection/` | `sample.py` → `proposal.py` → `validate.py`: build the reflection workspace from trajectories, propose one patch, validate and commit |
| Tools | `tool/` | Shared `agent_loop`, sandboxed bash/python executors, `finish` patch schema, read-only `read_trajectory / read_skill / read_patch` |
| LLM serving | `vllm.sh`, `vllm_api.py` | OpenAI-compatible client for a local vLLM server (concurrency + RPM limiting, retries) |

## Set Up

**Use `git clone` to download this project**

```
git clone https://github.com/NEUIR/PASE.git
cd PASE
```

**Requirements**

- Python ≥ 3.10, `pip install openai pyyaml tqdm openpyxl numpy pandas` (see `eval/requirements.txt`)
- [Optional] **LibreOffice** — only needed for `--recalc` (recomputes formula caches before evaluation)
- [Optional, Linux] `unshare` — required by the `SkillRuntime` in `infer/spreadsheetbench/skill_infer.py` to mount skill programs read-only

**Configure the LLM endpoint**

```
cp config.example.yaml config.yaml
```

```yaml
llm:
  model: local-model          # must match --served-model-name in vllm.sh
  base_url: http://localhost:8019/v1
  api_key: EMPTY
  max_tokens: 32768
  timeout: 600
  temperature: 0.6            # paper setting (A.3); read by vllm_api.py when present
  concurrency: 1              # max parallel LLM requests
  enable_thinking: false      # passed as chat_template_kwargs
max_turns: 30                 # ReAct iterations per task during inference (50 during evolution)
exec_concurrency: 1           # parallel tasks
```

**Serve the open-weight model with vLLM**

```
VLLM_MODEL_PATH=/path/to/model bash vllm.sh
```

`vllm.sh` starts an OpenAI-compatible server on port `8019` (TP=4, bf16, `--max-model-len 131072`, `--tool-call-parser qwen3_xml`, `--reasoning-parser qwen3`, thinking disabled). Edit the script for a different model or GPU count. Any OpenAI-compatible endpoint works — just point `base_url` to it.

## Data

Benchmark sources are listed in [`dataset/dataset.txt`](dataset/dataset.txt):

| Benchmark | Source |
| --- | --- |
| SpreadsheetBench | https://huggingface.co/datasets/KAKA22/SpreadsheetBench |
| Domain-Spreadsheet | https://huggingface.co/datasets/Spreadsheet-RL/Spreadsheet-RL |
| WikiTQ | https://github.com/ppasupat/WikiTableQuestions |
| HiTab | https://github.com/microsoft/HiTab |

Expected directory layout (the inference scripts read `dataset.json` or a manifest from `--dataset_path`):

```
data/
├── spreadsheetbench/          # dataset.json + one folder per task (spreadsheet_path)
│   └── <spreadsheet_path>/
│       ├── 1_<id>_input.xlsx  # also 2_, 3_ for multi-case tasks
│       └── 1_<id>_answer.xlsx # ground truth (or _golden.xlsx)
├── domain_spreadsheet/        # dataset.json; <spreadsheet_path>/{input,answer}.xlsx
├── wikitq/                    # *.tsv or *.jsonl manifest (id, question, table path, answers) + .xlsx tables
└── hitab/                     # *.jsonl manifest (id, question, xlsx_path, answers) + .xlsx tables
```

## Inference

All scripts read `config.yaml` from the repo root by default (`--config` to override). Outputs go to `output/<benchmark>/<dataset>/<skill_name>_<model>/` and contain a `conv_*.jsonl` trajectory log plus the produced workbooks or `predictions.jsonl`. Add `--resume` to continue an interrupted run. Prompts are in each benchmark's `prompt_format.py`.

| Benchmark | Script | Key extra args | Output | Metric |
| --- | --- | --- | --- | --- |
| SpreadsheetBench | `infer/spreadsheetbench/inference.py` | `--dataset_path`, `--skill` | `{n}_{id}_output.xlsx` | Soft / Hard restriction |
| SpreadsheetBench (+programs) | `infer/spreadsheetbench/skill_infer.py` | `--skill`, `--task-ids`, `--test-case {1,2,3}`, `--output-dir` | same | same |
| Domain-Spreadsheet | `infer/domain_spreadsheet/inference.py` | `--dataset_path`, `--skill` | `<domain>/<id>_output.xlsx` | Pass@1 |
| WikiTQ | `infer/wikitq/inference.py` | `--dataset_path`, `--manifest`, `--skill` | `predictions.jsonl` | Accuracy |
| HiTab | `infer/hitab/inference.py` | `--dataset_path`, `--manifest`, `--skill` | `predictions.jsonl` | Accuracy |

**SpreadsheetBench**

```
# No Skill baseline (skill_name = base)
python infer/spreadsheetbench/inference.py --dataset_path data/spreadsheetbench --dataset run

# Text-only skill: a directory with SKILL.md (injected into the prompt; other files are copied into the workspace)
python infer/spreadsheetbench/inference.py --dataset_path data/spreadsheetbench --skill path/to/text_skill

# PASE: a skill library whose sub-dirs contain skill.md [+ program.py]; programs are merged and
# exposed to the agent as read-only bash functions `skill_<name> '<JSON args>'`
python infer/spreadsheetbench/skill_infer.py --skill path/to/pase_skill \
    --dataset_path data/spreadsheetbench --output-dir output/spreadsheetbench/run/pase_model

# LLM Skill baseline: single-call skill generation → skill/spreadsheetbench/llm_skill_<model>/SKILL.md
python infer/spreadsheetbench/llm_skill.py
```

**Domain-Spreadsheet / WikiTQ / HiTab**

```
python infer/domain_spreadsheet/inference.py --dataset_path data/domain_spreadsheet --skill path/to/text_skill
python infer/wikitq/inference.py            --dataset_path data/wikitq --manifest data/wikitq/test.tsv   --skill path/to/text_skill
python infer/hitab/inference.py             --dataset_path data/hitab  --manifest data/hitab/test.jsonl  --skill path/to/text_skill
```

For WikiTQ / HiTab the agent writes the answer to cell `A1` of `output.xlsx` (one value per line); the inference script reads it back into `predictions.jsonl`.

## Evaluation

Evaluate one run directory at a time. Use `--recalc` if the agent may leave formulas without cached values.

```
# SpreadsheetBench — Hard / Soft accuracy overall and per instruction_type
python eval/spreadsheetbench/evaluation.py \
    --output_path output/spreadsheetbench/run/pase_model \
    --dataset_path data/spreadsheetbench \
    [--test-cases 1|3] [--recalc]

# Domain-Spreadsheet — Pass@1 overall and per domain (Fin / HR / RE / Sales / SC)
python eval/domain_spreadsheet/evaluation.py \
    --output_path output/domain_spreadsheet/run/base_model \
    --dataset_path data/domain_spreadsheet [--recalc]

# WikiTQ / HiTab — official denotation accuracy
python eval/wikitq/evaluation.py --predictions output/wikitq/run/base_model/predictions.jsonl \
    --manifest data/wikitq/test.tsv --dataset-path data/wikitq [--canonical-json canonical.json]
python eval/hitab/evaluation.py  --predictions output/hitab/run/base_model/predictions.jsonl \
    --manifest data/hitab/test.jsonl --dataset-path data/hitab
```

`reflection/evaluate_output.py` is a standalone cell-level diagnostic CLI (expected vs. actual value per cell); `sample.py` uses it to explain *why* a case failed.

## Skill Evolution

### Skill format

Each skill is a directory; the Markdown document and the program are patched independently.

```
path/to/pase_skill/
└── <skill_name>/                  # snake_case, must equal the public function name in program.py
    ├── skill.md                   # required
    │   ---
    │   name: <skill_name>
    │   description: ...
    │   ---
    │   ## When to Apply
    │   ## Rules
    │   ## Program                 # only if program.py exists: parameters + calling examples
    └── program.py                 # optional: imports + literal constants + exactly one public function
```

Programs from all skills are merged (shared imports / helpers / constants de-duplicated), mounted read-only under `/skills`, and callable from bash as `skill_<name> '{"arg": ...}'` or `from program import <name>`.

### One evolution iteration

Paper setting (A.3): **10 evolution steps**, batch size **k = 8** tasks per step (successful + failed), proposer ReAct limit **50**, validation on a held-out split, repeated over **3 independent runs**. Evolution state (`skill.json`, `trajectory.json`, `history.json`) is kept **outside** the reflection workspace and passed explicitly.

```
# (0) Run the executor with the current skills and score it
python infer/spreadsheetbench/skill_infer.py --skill path/to/current_skill --dataset_path data/spreadsheetbench_train \
    --output-dir output/iter0
python eval/spreadsheetbench/evaluation.py --output_path output/iter0 --dataset_path data/spreadsheetbench_train \
    --result-path output/iter0/eval.json

# (1) Sample k tasks (success + fail), materialize input/answer/output workbooks and cell-level diagnostics
python reflection/sample.py \
    --eval-file output/iter0/eval.json --output-path output/iter0 \
    --dataset-path data/spreadsheetbench_train --skill-dir path/to/current_skill \
    --tmp-root workspace/iter1 \
    --trajectory-file state/trajectory.json --skill-file state/skill.json \
    --iter 1 --n-success 4 --n-fail 4 --seed 20

# (2) Skill Proposer Agent: read_trajectory / read_skill / read_patch on demand → finish(patch)
python reflection/proposal.py \
    --workspace workspace/iter1 --results-dir workspace/iter1/proposal_results \
    --trajectory-file state/trajectory.json --skill-file state/skill.json \
    --history-file state/history.json --mode mixed --max-turns 50

# (3) Apply the patch, re-run inference + evaluation on validation, commit iff score >= prev score
python reflection/validate.py \
    --workspace workspace/iter1 \
    --skill-file state/skill.json \
    --proposal-file workspace/iter1/proposal_results/p0/proposal_output.json \
    --iteration 1 --mode fail \
    --dataset-path data/spreadsheetbench_val --prev-score <prev_score> \
    --history-out state/history.json --test-cases 1
```

- `proposal.py --mode {success|fail|mixed}` selects the proposer prompt (`reflection/prompts/*.txt`); `mixed` reflects over both successful and failed trajectories.
- A patch is one of `create` (full Markdown + optional program), `repair` (one-based line edits `{"line", "operator": "+|-", "content"}` on `skill` and/or `program`; an empty edit list leaves that component unchanged), or `delete`. Multiple edits are applied sequentially.
- `validate.py` writes `candidate_skill.json` and `validate_result.json` under `validate_<iter>_<mode>/`, and appends a `pass` / `no_pass` entry to the history; `--eval-only` scores without committing.

The three steps are run once per iteration (the paper reports 10); repeat with `--iter`/`--iteration` incremented and `--prev-score` set to the last accepted validation score.

## Results

**Overall performance** (Table 1; averaged over 3 runs). *Vrf* = Verified, *Soft* / *Hard* = SpreadsheetBench accuracy; FIN/HR/RE/SAL/SC and *Overall* = Domain-Spreadsheet Pass@1; WikiTQ / HiTab = accuracy.

| Model | Method | Vrf↑ | Soft↑ | Hard↑ | FIN↑ | HR↑ | RE↑ | SAL↑ | SC↑ | Overall↑ | WikiTQ↑ | HiTab↑ | **Avg.↑** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-27B | No Skill | 43.81 | 19.57 | 20.76 | 26.17 | 18.02 | 23.97 | 10.34 | 24.13 | 21.07 | 51.35 | 42.63 | 32.04 |
| | Human Skill | 64.76 | 42.67 | 25.58 | 53.09 | 41.80 | 43.45 | 38.70 | 42.36 | 44.02 | 70.23 | 46.90 | 48.97 |
| | LLM Skill | 43.69 | 31.75 | 17.69 | 28.64 | 30.09 | 33.33 | 27.20 | 37.75 | 31.91 | 83.45 | 67.60 | 46.16 |
| | Trace2Skill | 65.60 | 46.59 | 29.09 | 51.11 | 47.39 | 45.32 | 40.61 | 49.17 | 47.46 | 83.45 | 69.64 | 57.03 |
| | EvoSkill | 68.10 | 49.15 | 31.29 | 48.40 | 48.11 | 45.32 | 35.25 | 51.01 | 46.92 | 84.60 | 72.18 | 58.27 |
| | **PASE** | **82.98** | **53.07** | **37.57** | **54.32** | **50.45** | **51.69** | 39.85 | **53.22** | **50.76** | **85.39** | **74.10** | **62.79** |
| Qwen3.7-Plus | No Skill | 51.07 | 35.65 | 22.66 | 19.75 | 24.68 | 26.59 | 22.22 | 25.23 | 23.78 | 84.52 | 65.92 | 45.15 |
| | Human Skill | 67.02 | 45.83 | 29.53 | 54.81 | 43.60 | 43.82 | 36.40 | 39.23 | 43.77 | 85.00 | 62.95 | 55.07 |
| | LLM Skill | 63.45 | 42.23 | 27.05 | 33.09 | 38.92 | 38.95 | 26.44 | 39.59 | 36.34 | 84.64 | 68.03 | 52.31 |
| | Trace2Skill | 69.88 | 47.05 | 30.56 | 52.10 | 50.09 | 47.94 | 43.30 | 53.22 | 50.17 | 84.80 | 72.24 | 59.28 |
| | EvoSkill | 78.93 | 52.83 | 36.70 | 55.31 | 52.07 | 53.56 | 42.15 | 54.51 | 52.29 | 86.54 | 74.29 | 62.95 |
| | **PASE** | **86.67** | **54.56** | **39.91** | **63.46** | **56.58** | **58.80** | **43.68** | **58.93** | **57.21** | 86.14 | **76.21** | **66.26** |
| Gemma-4-31B | No Skill | 49.05 | 34.67 | 21.20 | 34.81 | 42.34 | 39.33 | 32.95 | 39.96 | 38.60 | 83.06 | 63.01 | 48.87 |
| | Human Skill | 65.00 | 41.40 | 28.51 | 49.88 | 36.22 | 31.84 | 32.57 | 36.65 | 38.01 | 80.29 | 59.73 | 51.00 |
| | LLM Skill | 44.05 | 30.85 | 20.61 | 26.17 | 34.77 | 35.21 | 29.12 | 29.28 | 30.92 | 84.36 | 61.59 | 45.24 |
| | Trace2Skill | 59.05 | 38.69 | 27.63 | 44.20 | 43.96 | 40.82 | 35.63 | 45.12 | 42.84 | 83.53 | 65.86 | 53.11 |
| | EvoSkill | 70.83 | 44.81 | 29.09 | 46.91 | 46.31 | 43.82 | 37.16 | 47.70 | 45.30 | 82.19 | 68.96 | 56.37 |
| | **PASE** | **73.21** | **48.59** | **35.67** | **49.63** | **49.19** | **46.82** | 37.16 | **49.72** | **47.56** | 81.43 | **73.30** | **59.14** |

**Ablation** (Table 2, Qwen3.6-27B).

| Method | SpreadsheetBench (Vrf) | Domain-Spreadsheet (Overall) | TableQA (WikiTQ) | Avg.↑ |
| --- | --- | --- | --- | --- |
| Vanilla LLM | 43.81 | 21.07 | 42.63 | 35.84 |
| w/ Text Skill | 78.93 | 49.68 | 71.31 | 66.64 |
| w/ Programmatic Skill | 80.71 | 50.17 | 72.61 | 67.83 |
| **PASE** | **82.98** | **50.76** | **74.10** | **69.28** |
| w/o Program Evolution | 77.26 | 46.73 | 69.64 | 64.54 |
| w/o Adaptive Reading | 78.10 | 47.46 | 70.51 | 65.36 |
| w/o Skill Updating | 77.74 | 47.56 | 69.76 | 65.02 |

**Generalization of evolved skills** (Figure 4).

| In-domain (Trace2Skill) | Out-of-domain (PASE) |
| --- | --- |
| ![](/figs/in_domain.png) | ![](/figs/ood.png) |

## Repository Structure

```
PASE/
├── config.example.yaml        # LLM endpoint, concurrency, max_turns
├── vllm.sh / vllm_api.py      # vLLM server launcher + OpenAI-compatible client
├── dataset/dataset.txt        # benchmark sources
├── figs/                      # figures from the paper
├── infer/
│   ├── spreadsheetbench/      # inference.py, skill_infer.py (SkillRuntime), llm_skill.py, prompt_format.py
│   ├── domain_spreadsheet/    # inference.py, prompt_format.py
│   ├── wikitq/                # inference.py, prompt_format.py
│   └── hitab/                 # inference.py, prompt_format.py
├── eval/
│   ├── spreadsheetbench/      # evaluation.py, open_spreadsheet.py (LibreOffice recalc)
│   ├── domain_spreadsheet/    # evaluation.py
│   ├── wikitq/                # evaluation.py
│   ├── hitab/                 # evaluation.py
│   └── requirements.txt
├── reflection/
│   ├── sample.py              # sample success/fail tasks, build workspace + diagnostics
│   ├── proposal.py            # Skill Proposer Agent
│   ├── validate.py            # apply patch, re-evaluate, commit/reject
│   ├── evaluate_output.py     # cell-level workbook diagnostics
│   └── prompts/               # proposal.txt (mixed), success_proposal.txt, fail_proposal.txt
└── tool/
    ├── agent_loop.py          # generic ReAct loop shared by executor and proposer
    ├── exec_bash.py           # execute_bash_command tool (subprocess bash + sandbox guard)
    ├── exec_python.py         # unshare/chroot isolated Python (SkillRuntime)
    ├── finish.py              # finish(patch) JSON schema
    ├── reflection_records.py  # read_trajectory / read_skill / read_patch
    └── read_trajectory.py, read_skill.py, read_patch.py
```

## Contact

If you have questions, suggestions, and bug reports, please email:

```
2401906@stu.neu.edu.cn
```
