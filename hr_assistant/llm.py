"""DeepSeek（OpenAI 兼容 Chat Completions）客户端与配置读取，仅用标准库。

环境变量（可在 hr_assistant/.env 中配置，进程环境变量优先）：
    HR_LLM_API_KEY        必填，DeepSeek API Key
    HR_LLM_BASE_URL       可选，默认 https://api.deepseek.com
    HR_LLM_MODEL          可选，默认 deepseek-chat
    HR_LLM_TEMPERATURE    可选，默认 0.2
    HR_LLM_TIMEOUT        可选，默认 60（秒）
    HR_LLM_MAX_RETRIES    可选，默认 1（仅对连接失败 / 429 / 5xx 在开始接收流之前重试）
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """模型服务调用失败（配置、网络、HTTP 状态或流内错误）。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def load_env_file(path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """读取简单 KEY=VALUE 格式的 .env 文件，已存在的进程环境变量不被覆盖。"""
    path = Path(path)
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        os.environ.setdefault(key, value)
        loaded[key] = value
    return loaded


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.2
    timeout: float = 60.0
    max_retries: int = 1
    retry_backoff: float = 1.0

    @property
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "LLMConfig":
        load_env_file(env_path or DEFAULT_ENV_PATH)
        api_key = os.getenv("HR_LLM_API_KEY", "").strip()
        if not api_key or api_key.lower() in {"sk-...", "sk-xxx", "sk-your-key", "your-key", "changeme"}:
            raise LLMError(
                "未配置 HR_LLM_API_KEY（或仍是 .env.example 里的占位符）：请在 hr_assistant/.env 中"
                "把 HR_LLM_API_KEY 换成 DeepSeek 平台申请的真实 Key，或设置同名环境变量。"
            )
        return cls(
            api_key=api_key,
            base_url=os.getenv("HR_LLM_BASE_URL", "https://api.deepseek.com").strip(),
            model=os.getenv("HR_LLM_MODEL", "deepseek-chat").strip(),
            temperature=float(os.getenv("HR_LLM_TEMPERATURE", "0.2")),
            timeout=float(os.getenv("HR_LLM_TIMEOUT", "60")),
            max_retries=int(os.getenv("HR_LLM_MAX_RETRIES", "1")),
            retry_backoff=float(os.getenv("HR_LLM_RETRY_BACKOFF", "1.0")),
        )


class DeepSeekClient:
    """流式调用 /chat/completions，产出统一事件字典：

    - {"type": "reasoning_delta", "text": str}  模型返回 reasoning_content 时才有（如 deepseek-reasoner）
    - {"type": "text_delta", "text": str}
    - {"type": "completion", "content": str, "reasoning_content": str,
       "tool_calls": [{"id","name","arguments"}], "finish_reason": str|None, "usage": dict|None}
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._opener = urllib.request.build_opener()

    def stream_chat(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[dict]:
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "temperature": self.config.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        attempts = self.config.max_retries + 1
        last_error: LLMError | None = None
        resp = None
        for attempt in range(attempts):
            req = urllib.request.Request(self.config.endpoint, data=data, headers=headers, method="POST")
            try:
                resp = self._opener.open(req, timeout=self.config.timeout)
                break
            except urllib.error.HTTPError as exc:
                try:
                    body = exc.read().decode("utf-8", "ignore")[:500]
                except Exception:
                    body = ""
                last_error = LLMError(
                    f"模型服务返回 HTTP {exc.code}：{body.strip() or exc.reason}", status_code=exc.code
                )
                if exc.code in RETRYABLE_STATUS and attempt < attempts - 1:
                    time.sleep(self.config.retry_backoff * (attempt + 1))
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = LLMError(f"无法连接模型服务：{exc}")
                if attempt < attempts - 1:
                    time.sleep(self.config.retry_backoff * (attempt + 1))
                    continue
                raise last_error from exc
        if resp is None:
            raise last_error or LLMError("无法连接模型服务")

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in content_type:
            raw = resp.read().decode("utf-8", "ignore")
            detail = raw[:300]
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                    detail = str(parsed["error"].get("message", detail))
            except Exception:
                pass
            resp.close()
            raise LLMError(f"模型服务返回非流式响应：{detail}")

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: dict | None = None

        with resp:
            try:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue  # 跳过空行、SSE 注释（: keep-alive）等
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk, dict) and "error" in chunk:
                        err = chunk["error"]
                        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        raise LLMError(f"模型服务返回错误：{msg}")
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if rc:
                        reasoning_parts.append(rc)
                        yield {"type": "reasoning_delta", "text": rc}
                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        yield {"type": "text_delta", "text": text}
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] = fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
            except LLMError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise LLMError(f"读取模型响应流中断：{exc}") from exc

        tool_calls = [
            {
                "id": entry["id"] or f"call_{idx}",
                "name": entry["name"],
                "arguments": entry["arguments"] or "{}",
            }
            for idx, entry in sorted(tool_acc.items())
            if entry["name"]
        ]
        yield {
            "type": "completion",
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": usage,
        }
