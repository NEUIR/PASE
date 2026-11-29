"""通用 ReAct 执行循环：LLM → tool_calls → executor.execute → 追加结果。

推理（infer）、错误诊断（error_analysis.diagnose_event）、修复验证
（repair_verify）三处共用同一套循环协议；消息格式或工具协议有变化时只需改这里。
"""

import json

from vllm_api import get_llm_response  # noqa: E402
from tool.exec_bash import EXEC_BASH_SCHEMA  # noqa: E402


def agent_loop(messages, opt, executor, max_turns, tools=None,
               tool_names=("execute_bash_command", "execute_bash"),
               obs_limit=0, capture_tools=(), tool_handlers=None):
    """从 messages 现状出发跑 ReAct 循环，原地追加消息，直到模型纯文本收尾、
    API 返回 None、轮数耗尽、或命中 capture_tools（结构化提交）。

    参数:
        messages:    OpenAI 格式消息列表（原地追加）。
        opt:         vllm_api.Opt。
        executor:    有 .execute(command) -> str 的 bash executor。
        max_turns:   本段最多 LLM 调用次数。
        tools:       工具 schema，默认 [EXEC_BASH_SCHEMA]。
        tool_names:  视为代码执行的工具名。
        obs_limit:   >0 时，超过该长度的执行观察做头尾截断（各保留一半）；
                     报错堆栈通常在输出尾部，保留尾部即保留错误现场。
        capture_tools: 命中即捕获其 tool_call 参数（dict）、终止循环。用于
                     结构化提交（如 finish），不走 executor。
        tool_handlers: 可选的按工具名分派器。处理器接收完整参数 dict；命中后
                       不会调用 executor。用于只读的结构化工具。

    返回:
        {"last_command": 最后执行的 bash 命令,
         "turns": 实际 LLM 调用次数,
         "stopped": "text" | "api_none" | "exhausted" | "captured",
         "stop_msg": 终止时的 LLM 消息（仅 text），否则 None,
         "captured": 命中 capture_tools 时的参数 dict，否则 None}
    """
    if tools is None:
        tools = [EXEC_BASH_SCHEMA]
    last_command = ""
    turns = 0
    stopped = "exhausted"
    stop_msg = None
    captured = None
    tool_handlers = tool_handlers or {}
    for _ in range(max_turns):
        msg = get_llm_response(messages, opt, tools=tools)
        turns += 1
        if msg is None:
            stopped = "api_none"
            break
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            stopped = "text"
            stop_msg = msg
            break
        assistant_msg = {"role": "assistant", "content": msg.content or ""}
        parsed = []
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                args = {}
            parsed.append({
                "id": tc.id, "type": "function",
                "function": {"name": tc.function.name,
                             "arguments": tc.function.arguments},
                "_parsed_args": args,
            })
        assistant_msg["tool_calls"] = [
            {k: v for k, v in tc.items() if not k.startswith("_")}
            for tc in parsed]
        messages.append(assistant_msg)

        stop_after = False
        for tc_data in parsed:
            name = tc_data["function"]["name"]
            args = tc_data["_parsed_args"]
            if name in tool_handlers:
                try:
                    result = tool_handlers[name](args)
                except Exception as e:
                    result = f"<returncode>-1</returncode>\n<output>Error: {e}</output>"
            elif name in tool_names:
                command = args.get("command", "")
                last_command = command
                try:
                    result = executor.execute(command)
                except Exception as e:
                    result = f"<returncode>-1</returncode>\n<output>Error: {e}</output>"
            elif name in capture_tools:
                captured = args
                result = "(captured)"
                stop_after = True
            else:
                result = f"<returncode>-1</returncode>\n<output>Unknown tool: {name}</output>"
            if isinstance(result, dict):
                result = json.dumps(result, ensure_ascii=False)
            elif not isinstance(result, str):
                result = str(result)
            if obs_limit and len(result) > obs_limit:
                half = obs_limit // 2
                result = (result[:half] + "\n\n... [Output truncated] ...\n\n"
                          + result[-half:])
            messages.append({"role": "tool", "tool_call_id": tc_data["id"],
                             "content": result})
        if stop_after:
            stopped = "captured"
            break
    return {"last_command": last_command, "turns": turns, "stopped": stopped,
            "stop_msg": stop_msg, "captured": captured}
