"""FastAPI 服务：选工号登录（服务端会话）+ SSE 问答流 + 静态单页前端。

端点：
    GET  /                      单页前端
    GET  /api/health            {"llm_configured", "model", "llm_error"}
    GET  /api/accounts          选工号用的账号清单（不含敏感字段）
    POST /api/login             {"employee_id"} -> {"token", "session_id", "user"}
    POST /api/logout            X-Session-Token 头，销毁服务端会话
    POST /api/reset             X-Session-Token 头，清空当前会话对话历史
    POST /api/chat              {"message"}，X-Session-Token 头 -> text/event-stream

SSE 事件（data 均为 JSON）：
    meta           {"session_id"}
    reasoning_delta{"text"}             模型返回 reasoning_content 时才有
    text_delta     {"text"}
    answer_reset   {"narration"}        该轮文本是工具调用前的过渡说明：撤回已流出的文本，原文归入工具轨迹
    tool_started   {"call_id", "tool", "arguments"}
    tool_finished  {"call_id", "tool", "ok", "result", "error"?, "error_code"?}
    citation       {"chunk_id", "doc_title", "chapter_no", "chapter_title",
                    "article_no", "article_title", "citation", "text", "score", "matched_terms"}
    warning        {"message"}
    error          {"message"}
    done           {"rounds", "tools_used", "finish_reason"}

安全说明：
    - 身份只来自服务端会话（token -> SessionContext），请求体不允许指定他人；
    - 工具层仍按会话身份强制鉴权与审计，前端不是信任边界；
    - 「选工号进入」是演示级身份选择，不是密码认证，生产须替换为 SSO。
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from agent import DEFAULT_MAX_ROUNDS, AgentSession
from audit import AuditLogger
from identity import Employee, EmployeeDirectory, SessionContext, UnknownEmployeeError
from llm import DeepSeekClient, LLMConfig, LLMError
from retrieval import PolicyRetriever
from tools import ToolRuntime

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_MESSAGE_CHARS = 2000
SESSION_TTL_SECONDS = 24 * 3600

_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_CITATION_FIELDS = (
    "chunk_id",
    "doc_title",
    "chapter_no",
    "chapter_title",
    "article_no",
    "article_title",
    "citation",
    "text",
    "score",
    "matched_terms",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class LoginRequest(BaseModel):
    employee_id: str = Field(min_length=1, max_length=32)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _json_error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message, "error_code": code})


def _parse_json(text: str | None) -> object:
    if text is None or str(text).strip() == "":
        return {}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"_unparsed": str(text)[:500]}


@dataclass
class _UserSession:
    token: str
    ctx: SessionContext
    agent: AgentSession | None
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    busy: bool = False


class _SessionStore:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._items: dict[str, _UserSession] = {}

    def create(self, token: str, ctx: SessionContext, agent: AgentSession | None) -> _UserSession:
        with self.lock:
            self._evict_expired()
            state = _UserSession(token=token, ctx=ctx, agent=agent)
            self._items[token] = state
            return state

    def get(self, token: str | None) -> _UserSession | None:
        if not token:
            return None
        with self.lock:
            self._evict_expired()
            state = self._items.get(token)
            if state is not None:
                state.last_seen = time.time()
            return state

    def pop(self, token: str | None) -> _UserSession | None:
        if not token:
            return None
        with self.lock:
            return self._items.pop(token, None)

    def _evict_expired(self) -> None:
        deadline = time.time() - SESSION_TTL_SECONDS
        for token in [t for t, s in self._items.items() if s.last_seen < deadline and not s.busy]:
            self._items.pop(token, None)


def _public_user(emp: Employee, directory: EmployeeDirectory) -> dict:
    return {
        "employee_id": emp.employee_id,
        "name": emp.name,
        "department": emp.department,
        "position": emp.position,
        "level": emp.level,
        "employment_status": emp.employment_status,
        "is_supervisor": bool(directory.direct_reports(emp.employee_id)),
    }


def _audit_session(audit: AuditLogger, ctx: SessionContext, event: str, **extra) -> None:
    audit.log(
        {
            "event": event,
            "session_id": ctx.session_id,
            "actor_id": ctx.current_user.employee_id,
            "actor_name": ctx.current_user.name,
            **extra,
        }
    )


def create_app(
    *,
    directory: EmployeeDirectory | None = None,
    retriever: PolicyRetriever | None = None,
    audit_path: str | Path | None = None,
    client: DeepSeekClient | None = None,
    llm_config: LLMConfig | None = None,
    resolve_llm: bool = True,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """构建 FastAPI 应用。默认读取 hr_assistant/.env 与本地数据；测试可注入依赖。"""
    directory = directory or EmployeeDirectory.from_csv()
    retriever = retriever or PolicyRetriever.from_markdown(BASE_DIR / "data" / "hr_policy_zh.md")
    audit = AuditLogger(audit_path)
    runtime = ToolRuntime(directory=directory, retriever=retriever, audit=audit)

    llm_error: str | None = None
    if client is not None:
        pass
    elif resolve_llm:
        try:
            cfg = llm_config or LLMConfig.from_env()
            client = DeepSeekClient(cfg)
        except LLMError as exc:
            llm_error = str(exc)
    else:
        llm_error = "未配置 HR_LLM_API_KEY：请在 hr_assistant/.env 中填写（参考 .env.example），或设置同名环境变量。"

    model = client.config.model if client is not None else None
    store = _SessionStore()
    index_html = Path(static_dir or STATIC_DIR) / "index.html"

    app = FastAPI(title="HR 自助问答助手（示例）", docs_url=None, redoc_url=None)

    # ---------- 静态页 ----------
    @app.get("/")
    def index() -> Response:
        if not index_html.exists():
            return JSONResponse(status_code=500, content={"error": "前端文件缺失：static/index.html"})
        return FileResponse(index_html, media_type="text/html; charset=utf-8")

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    # ---------- 基础信息 ----------
    @app.get("/api/health")
    def health() -> dict:
        return {
            "llm_configured": client is not None,
            "model": model,
            "llm_error": llm_error,
        }

    @app.get("/api/accounts")
    def accounts() -> dict:
        return {"accounts": directory.login_accounts()}

    # ---------- 会话 ----------
    @app.post("/api/login")
    def login(req: LoginRequest) -> JSONResponse:
        try:
            emp = directory.get(req.employee_id.strip())
        except UnknownEmployeeError:
            return _json_error(404, "unknown_employee", f"工号不存在：{req.employee_id}")
        token = secrets.token_urlsafe(24)
        session_id = "web-" + secrets.token_hex(4)
        ctx = SessionContext(current_user=emp, session_id=session_id)
        agent = (
            AgentSession(runtime, ctx, client, max_rounds=max_rounds) if client is not None else None
        )
        store.create(token, ctx, agent)
        _audit_session(audit, ctx, "login", channel="web")
        return JSONResponse(
            {"token": token, "session_id": session_id, "user": _public_user(emp, directory)}
        )

    @app.post("/api/logout")
    def logout(x_session_token: str | None = Header(default=None)) -> JSONResponse:
        state = store.pop(x_session_token)
        if state is None:
            return _json_error(401, "unauthorized", "会话不存在或已失效。")
        if state.agent is not None:
            state.agent.reset()
        _audit_session(audit, state.ctx, "logout", channel="web")
        return JSONResponse({"ok": True})

    @app.post("/api/reset")
    def reset(x_session_token: str | None = Header(default=None)) -> JSONResponse:
        state = store.get(x_session_token)
        if state is None:
            return _json_error(401, "unauthorized", "会话不存在或已失效，请重新选择身份进入。")
        if state.agent is not None:
            state.agent.reset()
        _audit_session(audit, state.ctx, "conversation_reset", channel="web")
        return JSONResponse({"ok": True})

    # ---------- 问答流 ----------
    @app.post("/api/chat")
    def chat(req: ChatRequest, x_session_token: str | None = Header(default=None)):
        state = store.get(x_session_token)
        if state is None:
            return _json_error(401, "unauthorized", "会话不存在或已失效，请重新选择身份进入。")
        message = req.message.strip()
        if not message:
            return _json_error(400, "empty_message", "问题不能为空。")

        if client is None or state.agent is None:
            def missing_llm() -> Iterator[str]:
                yield _sse("error", {"message": llm_error or "模型服务未配置。"})
                yield _sse("done", {"rounds": 0, "tools_used": [], "finish_reason": None})

            return StreamingResponse(missing_llm(), media_type="text/event-stream", headers=_SSE_HEADERS)

        with store.lock:
            if state.busy:
                return _json_error(409, "busy", "当前会话正在回答上一条问题，请稍候。")
            state.busy = True

        def stream() -> Iterator[str]:
            try:
                yield _sse("meta", {"session_id": state.ctx.session_id})
                for ev in state.agent.ask(message):
                    kind = ev[0]
                    if kind == "reasoning_delta":
                        yield _sse("reasoning_delta", {"text": ev[1]})
                    elif kind == "text_delta":
                        yield _sse("text_delta", {"text": ev[1]})
                    elif kind == "answer_reset":
                        yield _sse("answer_reset", {"narration": ev[1]})
                    elif kind == "tool_started":
                        _, call_id, name, args_json = ev
                        yield _sse(
                            "tool_started",
                            {"call_id": call_id, "tool": name, "arguments": _parse_json(args_json)},
                        )
                    elif kind == "tool_finished":
                        _, call_id, name, result_json = ev
                        result = _parse_json(result_json)
                        ok = not (isinstance(result, dict) and "error" in result)
                        payload: dict = {"call_id": call_id, "tool": name, "ok": ok, "result": result}
                        if not ok:
                            payload["error"] = result.get("error")
                            payload["error_code"] = result.get("error_code")
                        yield _sse("tool_finished", payload)
                        if name == "search_hr_policy" and ok and isinstance(result, dict):
                            for hit in result.get("hits") or []:
                                if isinstance(hit, dict):
                                    cite = {k: hit.get(k) for k in _CITATION_FIELDS}
                                    cite["query"] = result.get("query")
                                    yield _sse("citation", cite)
                    elif kind == "warning":
                        yield _sse("warning", {"message": ev[1]})
                    elif kind == "error":
                        yield _sse("error", {"message": ev[1]})
                    elif kind == "done":
                        yield _sse("done", ev[1])
            except Exception as exc:  # 未预期异常也要给前端一个明确的结束事件
                yield _sse("error", {"message": f"服务端内部错误：{exc}"})
                yield _sse("done", {"rounds": 0, "tools_used": [], "finish_reason": None})
            finally:
                with store.lock:
                    state.busy = False

        return StreamingResponse(stream(), media_type="text/event-stream", headers=_SSE_HEADERS)

    app.state.session_store = store
    app.state.llm_configured = client is not None
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HR_APP_HOST", "127.0.0.1")
    port = int(os.getenv("HR_APP_PORT", "8760"))
    uvicorn.run(app, host=host, port=port, log_level="info")
