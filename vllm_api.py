

import os
import time
import yaml
import logging
import threading
from pathlib import Path
from typing import List, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)

_MAX_RETRIES = 5

# ---- 并发 & 限速控制 ----
_llm_semaphore: Optional[threading.Semaphore] = None
_rpm_limit: int = 0
_rpm_lock = threading.Lock()
_rpm_timestamps: List[float] = []


def set_llm_concurrency(n: int):
    """设置 LLM 最大并发请求数。"""
    global _llm_semaphore
    _llm_semaphore = threading.Semaphore(n) if n > 0 else None


def set_rpm_limit(rpm: int):
    """设置每分钟最大请求数（0 表示不限）。"""
    global _rpm_limit
    _rpm_limit = rpm


def _wait_for_rpm():
    """如果设置了 RPM 限制，等待直到可以发送请求。"""
    if _rpm_limit <= 0:
        return
    with _rpm_lock:
        now = time.time()
        global _rpm_timestamps
        _rpm_timestamps = [t for t in _rpm_timestamps if now - t < 60]
        if len(_rpm_timestamps) >= _rpm_limit:
            wait = 60 - (now - _rpm_timestamps[0])
            if wait > 0:
                time.sleep(wait)

# ---- 加载 config.yaml ----
_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(config_file: str = None) -> dict:
    """加载配置。默认 codeskill/config.yaml；可显式指定路径（相对路径按仓库根解析）。

    显式指定但文件不存在 → 报错退出（防止静默回落到默认配置导致前后步骤模型不一致）；
    默认文件不存在 → 返回 {}（维持原行为）。
    """
    path = _CONFIG_PATH
    if config_file:
        p = Path(config_file)
        path = p if p.is_absolute() else _CONFIG_PATH.parent / p
        if not path.exists():
            print(f"[ERROR] 配置文件不存在: {path}")
            raise SystemExit(1)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class Opt:
    """简单的配置对象，从 config.yaml 的 llm 段构建。"""

    def __init__(self, llm_cfg: dict):
        self.model = llm_cfg.get("model", "")
        self.api_key = llm_cfg.get("api_key", "EMPTY")
        self.base_url = llm_cfg.get("base_url", "http://localhost:8019/v1")
        self.max_tokens = llm_cfg.get("max_tokens", 32768)
        self.timeout = llm_cfg.get("timeout", 600)
        self.enable_thinking = llm_cfg.get("enable_thinking", None)
        self.temperature = llm_cfg.get("temperature", None)


def get_llm_response(messages: List[dict], opt: Optional[Opt] = None,
                     tools: Optional[list] = None,
                     stop: Optional[List[str]] = None,
                     max_retries: int = _MAX_RETRIES):
    """调用 LLM API，内置重试机制，统一返回 message 对象。

    参数:
        messages: List[dict] - 标准 OpenAI 格式消息列表
                  [{"role": "user", "content": "..."}, ...]
        opt: 配置对象，为 None 时从 config.yaml 加载
        tools: OpenAI tools 格式工具列表（可选），传入后启用 function calling
        stop: List[str] - 停止序列。None 表示不限。
        max_retries: 最大重试次数

    返回:
        response.choices[0].message 对象（含 .content 和 .tool_calls）
        全部失败返回 None；全部报错抛出最后一次异常
    """
    if opt is None:
        config = load_config()
        opt = Opt(config.get("llm", {}))

    api_key = getattr(opt, "api_key", "EMPTY") or "EMPTY"
    base_url = getattr(opt, "base_url", "http://localhost:8019/v1")
    timeout = getattr(opt, "timeout", 600)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    extra_body = {}
    if getattr(opt, "enable_thinking", None) is not None:
        extra_body["chat_template_kwargs"] = {"enable_thinking": opt.enable_thinking}

    if _llm_semaphore:
        _llm_semaphore.acquire()

    last_error = None
    try:
        for attempt in range(1, max_retries + 1):
            _wait_for_rpm()
            try:
                create_kwargs = dict(
                    messages=messages,
                    model=opt.model,
                    max_tokens=getattr(opt, "max_tokens", 32768),
                )
                if getattr(opt, "temperature", None) is not None:
                    create_kwargs["temperature"] = opt.temperature
                if extra_body:
                    create_kwargs["extra_body"] = extra_body
                if stop:
                    create_kwargs["stop"] = stop
                if tools:
                    create_kwargs["tools"] = tools
                    create_kwargs["tool_choice"] = "auto"

                chat_completion = client.chat.completions.create(**create_kwargs)
                msg = chat_completion.choices[0].message

                if _rpm_limit > 0:
                    with _rpm_lock:
                        _rpm_timestamps.append(time.time())

                if msg.tool_calls or (msg.content and msg.content.strip()):
                    if attempt > 1:
                        logger.info(f"[Retry] 第 {attempt} 次尝试成功")
                    return msg

                logger.warning(f"[Retry] LLM 返回空内容 (attempt {attempt}/{max_retries})")
                last_error = None

            except Exception as e:
                last_error = e
                logger.warning(f"[Retry] API 报错: {type(e).__name__}: {str(e)[:100]} (attempt {attempt}/{max_retries})")

            if attempt < max_retries:
                wait = 2 ** (attempt - 1)
                time.sleep(wait)
    finally:
        if _llm_semaphore:
            _llm_semaphore.release()

    if last_error is not None:
        raise last_error
    return None


def get_llm_structured(messages, opt, validate_fn, stop=None, max_retries=5):
    """调用 LLM 输出结构化内容，并用 validate_fn 校验。

    validate_fn(response_text) -> result：返回非 None 视为有效（明确的 skip 或真实内容），
    返回 None 视为无效（空/解析失败/格式不对）→ 重试。最多 max_retries 次。
    全部失败返回 None。重试静默，不打印到前端。
    """
    for _ in range(max_retries):
        try:
            msg = get_llm_response(messages, opt, stop=stop)
        except Exception:
            continue
        if not msg or not msg.content:
            continue
        result = validate_fn(msg.content)
        if result is not None:
            return result
    return None
