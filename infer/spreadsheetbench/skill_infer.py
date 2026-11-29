from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import keyword
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infer.spreadsheetbench.inference import _detect_test_cases, _resolve_input_path, _load_config
from infer.spreadsheetbench.prompt_format import PROMPT_SKILL_TOOLCALL_FORMAT
from tool.agent_loop import agent_loop
from tool.exec_bash import EXEC_BASH_SCHEMA, format_observation
from tool.exec_python import PythonExecutor
from vllm_api import Opt, set_llm_concurrency, set_rpm_limit


def _module(source: str):
    tree = ast.parse(source)
    public, support = {}, []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in public:
                raise ValueError(f"duplicate function: {node.name}")
            if node.name.startswith("_"):
                support.append(node)
            else:
                public[node.name] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                raise ValueError("wildcard imports are not supported")
            support.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            ast.literal_eval(node.value)  # shared constants; no import-time calls
            support.append(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # module docstring
        else:
            raise ValueError("program modules may contain functions, imports and literal constants only")
    return public, support


def validate_program(source: str, name: str) -> str | None:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
        return "program skill name must be a public Python identifier"
    if not isinstance(source, str) or not source.strip():
        return "missing program"
    try:
        public, _ = _module(source)
        if set(public) != {name}:
            return f"program must define exactly one public function: {name}"
        fn = public[name]
        pending = list(fn.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return "program must be a normal function, not a generator"
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                pending.extend(ast.iter_child_nodes(node))
        compile(source, f"<program:{name}>", "exec")
    except (SyntaxError, ValueError, TypeError) as exc:
        return f"invalid program: {exc}"
    return None


def validate_skill_content(content: str, has_program: bool | None,
                           require_frontmatter: bool = False) -> str | None:
    """Check Markdown sections and, for create, the required frontmatter."""
    if require_frontmatter:
        lines = content.splitlines()
        if not lines or lines[0].strip() != "---":
            return "skill must start with YAML frontmatter"
        try:
            end = next(i for i, line in enumerate(lines[1:], start=1)
                       if line.strip() == "---")
        except StopIteration:
            return "skill YAML frontmatter is not closed"
        frontmatter = "\n".join(lines[1:end])
        if not re.search(r"(?m)^name:\s*\S+", frontmatter):
            return "skill frontmatter requires name"
        if not re.search(r"(?m)^description:\s*\S+", frontmatter):
            return "skill frontmatter requires description"
    sections = []
    fence = None
    for line in content.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
            elif sections and line.strip():
                sections[-1][1].append(line)
            continue
        if marker:
            fence = marker[1]
            continue
        heading = re.match(r"^ {0,3}##[ \t]+(.+?)\s*$", line)
        if heading:
            title = re.sub(r"[ \t]+#+$", "", heading[1]).strip()
            sections.append((title, []))
        elif sections and line.strip() and not re.match(r"^ {0,3}#{1,6}(?:[ \t]|$)", line):
            sections[-1][1].append(line)

    base = ["When to Apply", "Rules"]
    layouts = [base, base + ["Program"]] if has_program is None else [base + (["Program"] if has_program else [])]
    if [name for name, _ in sections] not in layouts:
        expected = " or ".join(", ".join(f"## {name}" for name in layout) for layout in layouts)
        return f"skill_content must contain exactly these level-2 sections in order: {expected}"
    for name, body in sections:
        if not body:
            return f"skill_content section ## {name} must not be empty"
    return None


def _validate_line_edits(edits, field: str) -> str | None:
    """Validate the one-based line edits used by reflection_v3 repairs."""
    if not isinstance(edits, list):
        return f"{field} must be a list"
    for index, edit in enumerate(edits, start=1):
        if not isinstance(edit, dict):
            return f"{field}[{index}] must be an object"
        if set(edit) - {"line", "operator", "content"}:
            return f"{field}[{index}] must contain only line, operator, content"
        line = edit.get("line")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            return f"{field}[{index}].line must be a positive integer"
        if edit.get("operator") not in {"+", "-"}:
            return f"{field}[{index}].operator must be '+' or '-'"
        if edit.get("operator") == "+" and not isinstance(edit.get("content"), str):
            return f"{field}[{index}].content is required for '+' edits"
        if "content" in edit and not isinstance(edit.get("content"), str):
            return f"{field}[{index}].content must be a string"
    return None


def validate_patch(proposal: dict) -> str | None:
    if not isinstance(proposal, dict):
        return "patch must be an object"
    allowed = {"operation", "name", "skill", "program"}
    unexpected = set(proposal) - allowed
    if unexpected:
        return "unexpected patch fields: " + ", ".join(sorted(unexpected))
    operation = proposal.get("operation")
    if operation not in ("create", "repair", "delete"):
        return "invalid operation; use create, repair, or delete"
    name = proposal.get("name")
    if not isinstance(name, str) or not name.strip():
        return "missing name"
    if name != name.strip() or Path(name).name != name or name.startswith('.') or '/' in name or '\\' in name:
        return "invalid skill name"
    skill = proposal.get("skill")
    program = proposal.get("program")
    if operation == "create":
        if not isinstance(skill, str) or not skill.strip():
            return "create requires full Markdown in skill"
        if "program" in proposal and not isinstance(program, str):
            return "create program must be a source string"
        content_problem = validate_skill_content(
            skill, bool(program and program.strip()), require_frontmatter=True)
        if content_problem:
            return content_problem
        if program and program.strip():
            problem = validate_program(program, name)
            if problem:
                return problem
    elif operation == "repair":
        if not skill and not program:
            return "repair requires at least one non-empty skill or program edit list"
        for field, edits in (("skill", skill), ("program", program)):
            if edits is None:
                continue
            problem = _validate_line_edits(edits, field)
            if problem:
                return problem
    elif skill is not None or program is not None:
        return "delete takes only operation and name"
    return None


def normalize_skill(item: dict) -> dict:
    """Normalize a skill's optional program source."""
    result = dict(item)
    if not isinstance(result.get("skill"), str):
        raise ValueError(f"{item.get('name')}: skill must contain Markdown text")
    legacy = result.pop("action_program", "")
    verifier = result.pop("verify_program", "")
    if verifier:
        raise ValueError(f"{item.get('name')}: verify_program is no longer supported; migrate the skill explicitly")
    source = result.get("program", "")
    if not isinstance(source, str) or not isinstance(legacy, str):
        raise ValueError(f"{item.get('name')}: program must be text")
    if source.strip() and legacy.strip():
        raise ValueError(f"{item.get('name')}: both program and legacy action_program are present")
    result["program"] = (source if source.strip() else legacy) or ""
    return result


def _bindings(node):
    if isinstance(node, ast.FunctionDef):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [a.asname or (a.name.split('.')[0] if isinstance(node, ast.Import) else a.name)
                for a in node.names]
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]


def combine_programs(skills: list[dict]) -> str:
    """Merge source fragments, deduplicating shared imports/helpers/constants."""
    nodes, seen, bindings = [], set(), {}
    for item in sorted(skills, key=lambda row: row["name"]):
        source = normalize_skill(item)["program"]
        if not source.strip():
            continue
        error = validate_program(source, item["name"])
        if error:
            raise ValueError(f"{item['name']}: {error}")
        public, support = _module(source)
        for node in support + list(public.values()):
            key = ast.dump(node, include_attributes=False)
            if key in seen:
                continue
            for name in _bindings(node):
                if name in bindings and bindings[name] != key:
                    raise ValueError(f"conflicting module binding {name!r} in program")
                bindings[name] = key
            seen.add(key)
            nodes.append(node)
    future = [n for n in nodes if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    rest = [n for n in nodes if n not in future]
    return "\n\n".join(ast.unparse(n) for n in future + rest) + ("\n" if nodes else "")


def load_skill_directory(directory: str | Path) -> list[dict]:
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"skill directory does not exist: {directory}")
    markdown = directory / "skill.md"
    if markdown.is_file():
        program_path = directory / "program.py"
        if not program_path.is_file():
            raise ValueError(f"{directory}: missing program.py")
        source = program_path.read_text(encoding="utf-8")
        if source.strip():
            error = validate_program(source, directory.name)
            if error:
                raise ValueError(f"{program_path}: {error}")
        return [{"name": directory.name,
                 "skill": markdown.read_text(encoding="utf-8").strip(),
                 "program": source if source.strip() else ""}]
    if any(directory.glob("*.md")) or any(
        (directory / filename).is_file()
        for filename in ("program.py", "action_program.py", "verify_program.py")
    ):
        raise ValueError(f"{directory}: expected skill directories containing skill.md and program.py")
    items = []
    for child in sorted(directory.iterdir()):
        if child.is_dir() and not child.name.startswith('.') and child.name != '__pycache__':
            items.extend(load_skill_directory(child))
    names = [item["name"] for item in items]
    if len(names) != len(set(names)):
        raise ValueError("duplicate skill names across directories")
    return items


def write_skill_directory(skills: list[dict], directory: str | Path):
    directory = Path(directory)
    skills = [normalize_skill(item) for item in skills]
    names = []
    for item in skills:
        name = item.get("name", "")
        if not isinstance(name, str) or not name or Path(name).name != name or name.startswith('.') or name == '__pycache__' or '/' in name or '\\' in name:
            raise ValueError(f"invalid skill name: {name!r}")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("duplicate skill names")
    combine_programs(skills)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for item in skills:
        skill_dir = directory / item["name"]
        skill_dir.mkdir()
        (skill_dir / "skill.md").write_text(item["skill"], encoding="utf-8")
        (skill_dir / "program.py").write_text(item["program"], encoding="utf-8")


class SandboxedBashExecutor(PythonExecutor):
    """Writable task workspace; runtime and skill programs are read-only."""

    def __init__(self, work_dir, timeout=120, env_vars=None, read_only_mounts=None):
        super().__init__(work_dir, timeout, env_vars)
        self._shell = True
        self._workspace_read_only = False
        self._read_only_mounts = {
            str(Path(src).resolve(strict=True)): dst
            for src, dst in (read_only_mounts or {}).items()
        }
        self._env["PATH"] += ":/usr/bin:/bin"


_PROGRAM_RUNNER = '''import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("program", "/skills/program.py")
module = importlib.util.module_from_spec(spec)
sys.modules["program"] = module
spec.loader.exec_module(module)
name = sys.argv[1]
allowed = json.loads(__ALLOWED__)
if name not in allowed:
    raise ValueError("unknown skill program: " + name)
if len(sys.argv) > 3:
    raise ValueError("pass arguments as one JSON object or array")
args = json.loads(sys.argv[2]) if len(sys.argv) == 3 else {}
fn = getattr(module, name)
if isinstance(args, dict):
    result = fn(**args)
elif isinstance(args, list):
    result = fn(*args)
else:
    raise TypeError("arguments must be a JSON object or array")
if result is not None:
    print(json.dumps(result, ensure_ascii=False, default=str))
'''


class SkillRuntime:
    """One task's immutable optional programs and isolated bash execution."""

    def __init__(self, skill_dir, work_dir, timeout=120, obs_limit=6000):
        self.skills = load_skill_directory(skill_dir) if skill_dir else []
        self.program_source = combine_programs(self.skills)
        self.program_names = sorted(s["name"] for s in self.skills if s.get("program"))
        self.action_list = []
        self.events = []
        self.obs_limit = obs_limit
        self._temp = tempfile.TemporaryDirectory(prefix="skill-runtime-")
        programs = Path(self._temp.name) / "programs"
        programs.mkdir()
        (programs / "program.py").write_text(self.program_source, encoding="utf-8")
        runner = _PROGRAM_RUNNER.replace("__ALLOWED__", repr(json.dumps(self.program_names)))
        (programs / "program_runner.py").write_text(runner, encoding="utf-8")
        try:
            self.bash = SandboxedBashExecutor(
                work_dir, timeout,
                env_vars={"BASH_ENV": "/skills/bash_env", "PYTHONPATH": "/skills"},
                read_only_mounts={str(programs): "/skills"},
            )
            python = shlex.quote(self.bash._python_bin)
            shell = "\n".join(
                f'skill_{name}() {{ {python} /skills/program_runner.py {shlex.quote(name)} "$@"; }}'
                for name in self.program_names
            )
            (programs / "bash_env").write_text(shell + "\n", encoding="utf-8")
        except Exception:
            self._temp.cleanup()
            raise

    def prompt_content(self):
        parts = [f"## {s['name']}\n{s['skill']}" for s in self.skills]
        if self.program_names:
            parts.append("## Available programs\n"
                         "These are optional executable skill functions. Call a registered bash command with "
                         "one JSON object of keyword arguments or one JSON array of positional arguments. "
                         "They can also be imported with `from program import <name>` in Python.")
            functions = {n.name: n for n in ast.parse(self.program_source).body if isinstance(n, ast.FunctionDef)}
            for name in self.program_names:
                parts.append(f"- `{name}({ast.unparse(functions[name].args)})` → "
                             f"bash: `skill_{name} '<JSON arguments>'`")
        parts.append(
            "## Execution environment\nEach bash call starts in /workspace, which contains input.xlsx. "
            "Save the result as /workspace/output.xlsx. "
            "Skill programs are mounted read-only under /skills."
        )
        return "\n\n".join(parts)

    def execute(self, command):
        if not isinstance(command, str) or not command.strip():
            return format_observation("command must be a non-empty string", -1)
        self.action_list.append(command)
        observation = self.bash.execute(command)
        if self.obs_limit and len(observation) > self.obs_limit:
            half = self.obs_limit // 2
            observation = observation[:half] + "\n... [Output truncated] ...\n" + observation[-half:]
        self.events.append({"step": len(self.action_list), "action": command,
                            "status": "executed", "observation": observation})
        return observation

    def close(self):
        self.bash.close()
        self._temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def run_case(data, dataset_path, workspace_root, opt, test_case_idx=1):
    task_id = str(data["id"])
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", task_id):
        raise ValueError(f"invalid task id: {task_id!r}")
    workspace = Path(workspace_root) / f"{task_id}_{test_case_idx}"
    record = {"id": data["id"], "test_case": test_case_idx,
              "instruction_type": data.get("instruction_type", ""),
              "conversation": [], "action_list": [], "action_events": []}
    runtime = None
    try:
        source = _resolve_input_path(data, str(dataset_path), test_case_idx)
        if source is None:
            record["status"] = "skip_no_input"
            return record
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)
        shutil.copy2(source, workspace / "input.xlsx")
        runtime = SkillRuntime(
            opt.skill_dir, str(workspace), timeout=opt.bash_timeout,
            obs_limit=opt.obs_limit)
        prompt = PROMPT_SKILL_TOOLCALL_FORMAT.format_map({
            "instruction": data["instruction"], "spreadsheet_path": "input.xlsx",
            "answer_position": data["answer_position"], "output_path": "output.xlsx",
            "max_turn_num": opt.max_turn_num, "skill": runtime.prompt_content(),
        })
        messages = record["conversation"]
        messages.append({"role": "user", "content": prompt})
        result = agent_loop(
            messages, opt, runtime, opt.max_turn_num,
            tools=[EXEC_BASH_SCHEMA], tool_names=("execute_bash_command",),
            obs_limit=0,  # runtime already truncates execution logs
        )
        record["loop"] = {k: result[k] for k in ("turns", "stopped", "last_command")}
        record["status"] = "ok" if (workspace / "output.xlsx").is_file() else "no_output"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if runtime is not None:
            record["action_list"] = list(runtime.action_list)
            record["action_events"] = list(runtime.events)
            runtime.close()
    return record


def gen_solution(opt):
    output = Path(opt.output_dir)
    workspace_root = Path(opt.workspace_root)
    if output.exists() and any(output.iterdir()) and not opt.resume:
        if not opt.overwrite:
            raise ValueError(f"output exists: {output}; use --resume or --overwrite")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    workspace_root.mkdir(parents=True, exist_ok=True)
    log = output / f"conv_{opt.skill_name}_{opt.model}.jsonl"
    done = set()
    if opt.resume and log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            key = (str(row.get("id")), row.get("test_case"))
            if row.get("status") == "ok" and (output / f"{key[1]}_{key[0]}_output.xlsx").is_file():
                done.add(key)
    elif not opt.resume:
        log.write_text("", encoding="utf-8")
    data = json.loads((Path(opt.dataset_path) / "dataset.json").read_text(encoding="utf-8"))
    requested = set(opt.task_ids.split(',')) if opt.task_ids else None
    if requested:
        missing = requested - {str(row["id"]) for row in data}
        if missing:
            raise ValueError(f"task ids not found: {sorted(missing)}")
    tasks = []
    for row in data:
        if requested and str(row["id"]) not in requested:
            continue
        cases = _detect_test_cases(row, str(opt.dataset_path))
        for case in cases:
            if opt.test_case and case != opt.test_case:
                continue
            if (str(row["id"]), case) not in done:
                tasks.append((row, case))
    set_llm_concurrency(opt.concurrency)
    set_rpm_limit(opt.rpm)
    print(f"skill_infer: model={opt.model}, cases={len(tasks)}, skills={opt.skill_dir or '(none)'}", flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=opt.exec_concurrency) as pool:
        futures = [pool.submit(run_case, row, opt.dataset_path, workspace_root, opt, case)
                   for row, case in tasks]
        for future in as_completed(futures):
            record = future.result()
            if record["status"] == "ok":
                source = workspace_root / f"{record['id']}_{record['test_case']}" / "output.xlsx"
                shutil.copy2(source, output / f"{record['test_case']}_{record['id']}_output.xlsx")
            with log.open('a', encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"{record['id']}/{record['test_case']}: {record['status']}; "
                  f"{len(record['action_list'])} actions", flush=True)
            if record['status'] in {'error', 'skip_no_input'}:
                errors.append(f"{record['id']}/{record['test_case']}: {record.get('error', record['status'])}")
    print(f"conversation: {log}", flush=True)
    if errors:
        raise RuntimeError("Inference did not complete; fix and rerun before scoring:\n" + "\n".join(errors))


def parse_option(argv=None):
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', default=None)
    known, _ = pre_parser.parse_known_args(argv)
    cfg = _load_config(known.config)
    parser = argparse.ArgumentParser(description='SpreadsheetBench skill inference', parents=[pre_parser])
    parser.add_argument('--skill', default='')
    parser.add_argument('--dataset', default='run', help='Output directory label')
    parser.add_argument('--dataset_path', '--dataset-path', required=True,
                        help='Dataset directory containing dataset.json')
    parser.add_argument('--task-ids', default='', help='Comma-separated ids; omitted means all tasks')
    parser.add_argument('--test-case', type=int, choices=(1, 2, 3))
    parser.add_argument('--max_turn_num', '--max-turns', dest='max_turn_num', type=int,
                        default=cfg.get('max_turns', 30))
    parser.add_argument('--bash-timeout', '--bash_timeout', dest='bash_timeout', type=int, default=120)
    parser.add_argument('--obs-limit', type=int, default=6000)
    parser.add_argument('--exec-concurrency', type=int, default=cfg.get('exec_concurrency', 10))
    parser.add_argument('--output-dir')
    parser.add_argument('--workspace-root')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    llm = cfg.get('llm', {})
    opt = Opt(llm)
    vars(opt).update(vars(args))
    if not opt.model:
        parser.error('llm.model must be configured')
    opt.concurrency = llm.get('concurrency', 10)
    opt.rpm = llm.get('rpm', 0)
    opt.skill_dir = str((ROOT / opt.skill).resolve()) if opt.skill else ''
    opt.skill_name = Path(opt.skill_dir).name if opt.skill_dir else 'base'
    # Validate before submitting any LLM requests; never silently disable broken programs.
    if opt.skill_dir:
        skills = load_skill_directory(opt.skill_dir)
        combine_programs(skills)
    opt.dataset_path = str(Path(opt.dataset_path).resolve())
    opt.output_dir = str(Path(opt.output_dir).resolve()) if opt.output_dir else str(ROOT / 'output/spreadsheetbench' / opt.dataset / f'{opt.skill_name}_{opt.model}')
    opt.workspace_root = str(Path(opt.workspace_root).resolve()) if opt.workspace_root else str(Path(opt.output_dir) / '.workspaces')
    if opt.max_turn_num <= 0 or opt.exec_concurrency <= 0 or opt.bash_timeout <= 0:
        parser.error('turn, concurrency and timeout limits must be positive')
    return opt


if __name__ == '__main__':
    gen_solution(parse_option())
