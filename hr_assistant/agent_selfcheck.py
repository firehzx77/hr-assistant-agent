"""第 3 步自检：Agent Loop + DeepSeek 适配（离线，用本地假 OpenAI 兼容 SSE 服务）。

不依赖真实 API Key，验证：SSE 解析、流式转发、tool_calls 分片拼接、多工具同轮、
多轮工具回传、越权参数被拒、轮次上限、HTTP 错误重试与回滚、审计、配置读取。

在 hr_assistant 目录下运行：
    python -m agent_selfcheck
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import AgentSession, build_system_prompt
from audit import AuditLogger
from identity import EmployeeDirectory, SessionContext
from llm import DeepSeekClient, LLMConfig, LLMError, load_env_file
from retrieval import PolicyRetriever
from tools import ToolRuntime

BASE_DIR = Path(__file__).resolve().parent
AUDIT_PATH = BASE_DIR / "logs" / "selfcheck_step3_audit.jsonl"

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    RESULTS.append((ok, name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -> {detail}" if detail else ""))


class FakeLLMServer:
    """按脚本顺序对每个 /chat/completions 请求返回一个 SSE 流。"""

    def __init__(self, script: list[dict]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # 静音
                pass

            def _json(self, status: int, body: dict) -> None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path != "/v1/chat/completions":
                    self._json(404, {"error": {"message": "not found"}})
                    return
                with outer._lock:
                    outer.requests.append(body)
                    spec = outer.script.pop(0) if outer.script else {"status": 500, "body": {"error": {"message": "script exhausted"}}}
                if callable(spec):
                    spec = spec(body)
                if "status" in spec:
                    self._json(spec["status"], spec.get("body", {"error": {"message": "boom"}}))
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def emit(delta: dict | None = None, finish_reason=None) -> None:
                    chunk = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "deepseek-chat",
                        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
                    }
                    self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()

                if spec.get("noise"):
                    self.wfile.write(b": keep-alive\n\ndata: not-json\n\n")
                    self.wfile.flush()
                emit({"role": "assistant"})
                for piece in spec.get("reasoning_chunks", []):
                    emit({"reasoning_content": piece})
                for piece in spec.get("text_chunks", []):
                    emit({"content": piece})
                for idx, tc in enumerate(spec.get("tool_calls", [])):
                    emit(
                        {
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {"name": tc["name"], "arguments": ""},
                                }
                            ]
                        }
                    )
                    for piece in tc.get("arg_chunks", ["{}"]):
                        emit({"tool_calls": [{"index": idx, "function": {"arguments": piece}}]})
                finish = spec.get("finish_reason")
                if finish is None:
                    finish = "tool_calls" if spec.get("tool_calls") else "stop"
                emit({}, finish)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://127.0.0.1:{port}/v1"

    def __enter__(self) -> "FakeLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


def collect(session: AgentSession, question: str) -> list[tuple]:
    return list(session.ask(question))


def event_tags(events: list[tuple]) -> list[str]:
    return [e[0] for e in events]


def text_of(events: list[tuple]) -> str:
    return "".join(e[1] for e in events if e[0] == "text_delta")


def make_client(server: FakeLLMServer, *, max_retries: int = 1) -> DeepSeekClient:
    return DeepSeekClient(
        LLMConfig(
            api_key="test-key",
            base_url=server.base_url,
            model="deepseek-chat",
            temperature=0.2,
            timeout=5.0,
            max_retries=max_retries,
            retry_backoff=0.02,
        )
    )


def main() -> int:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if AUDIT_PATH.exists():
        AUDIT_PATH.unlink()

    directory = EmployeeDirectory.from_csv()
    retriever = PolicyRetriever.from_markdown(BASE_DIR / "data" / "hr_policy_zh.md")
    runtime = ToolRuntime(directory=directory, retriever=retriever, audit=AuditLogger(AUDIT_PATH))
    ctx = SessionContext(current_user=directory.get("1005"), session_id="selfcheck3-1005")

    # ---------- 0. 配置与提示词 ----------
    prompt = build_system_prompt(directory.get("1005"))
    check("刘思远" in prompt and "1005" in prompt, "系统提示词注入当前登录员工身份")
    check("search_hr_policy" in prompt and "严禁编造" in prompt, "系统提示词含检索与禁止编造约束")

    cfg_ok = False
    try:
        LLMConfig.from_env(BASE_DIR / "definitely_missing.env")
    except ValueError:
        cfg_ok = True
    except LLMError:
        cfg_ok = True
    check(cfg_ok, "缺少 HR_LLM_API_KEY 时配置读取报错")
    check(LLMConfig(api_key="k", base_url="https://api.deepseek.com/").endpoint == "https://api.deepseek.com/chat/completions", "默认端点拼接正确")
    check(LLMConfig(api_key="k", base_url="http://127.0.0.1:9/v1").endpoint == "http://127.0.0.1:9/v1/chat/completions", "自定义 base_url 拼接 /chat/completions")

    # ---------- 1. 单工具调用：年假余额 ----------
    script1 = [
        {"tool_calls": [{"id": "call_leave", "name": "get_my_leave_balance", "arg_chunks": ["{", "}"]}]},
        {"reasoning_chunks": ["用户问年假，", "先调取余额。"], "text_chunks": ["你当前年假剩余 ", "2 天", "（额度 10 + 结转 1 − 已用 9）。"], "noise": True},
    ]
    with FakeLLMServer(script1) as srv:
        client = make_client(srv)
        session = AgentSession(runtime, ctx, client)
        events = collect(session, "我还有几天年假？")
        tags = event_tags(events)
        check(tags[0] == "tool_started" and tags[1] == "tool_finished", "首轮事件顺序：tool_started → tool_finished", str(tags[:4]))
        res = json.loads(events[1][3])
        check(res.get("annual_leave", {}).get("remaining_days") == 2, "工具结果回传且余额计算正确（剩余 2 天）")
        check(tags.count("reasoning_delta") == 2 and tags.count("text_delta") == 3, "reasoning/text 增量逐块转发")
        check("noise" not in str(tags) and text_of(events) == "你当前年假剩余 2 天（额度 10 + 结转 1 − 已用 9）。", "忽略 SSE 注释/坏行并正确拼接答案", text_of(events))
        done = [e for e in events if e[0] == "done"][0][1]
        check(done == {"rounds": 2, "tools_used": ["get_my_leave_balance"], "finish_reason": "stop"}, "done 事件统计正确", str(done))
        check(len(srv.requests) == 2, "共 2 次模型请求（工具轮 + 总结轮）", str(len(srv.requests)))
        req1, req2 = srv.requests
        check(req1.get("stream") is True and len(req1.get("tools", [])) == 5, "请求带 stream=True 与 5 个工具定义")
        check(req1["messages"][0]["role"] == "system" and req1["messages"][-1] == {"role": "user", "content": "我还有几天年假？"}, "请求消息含系统提示词与用户问题")
        roles2 = [m["role"] for m in req2["messages"]]
        check(roles2 == ["system", "user", "assistant", "tool"], "第二轮消息含 assistant tool_calls 与 tool 结果", str(roles2))
        check(req2["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{}", "tool_calls 分片参数拼成 {}")
        check(len(session.messages) == 5 and session.messages[-1]["role"] == "assistant", "会话历史保留完整 5 条消息")
        check(all("reasoning_content" not in m for m in req2["messages"]), "不回传 reasoning 内容给模型")

        # ---------- 4. 同一会话追问（多轮记忆） ----------
        srv.script = [
            {"tool_calls": [{"id": "call_sick", "name": "get_my_leave_balance", "arg_chunks": ["{}"]}]},
            {"text_chunks": ["你病假剩余 7 天。"]},
        ]
        events = collect(session, "那病假还剩几天？")
        req_first = srv.requests[2]
        check(len(req_first["messages"]) == 6 and req_first["messages"][4]["role"] == "assistant", "追问请求携带历史对话（服务端会话记忆）")
        check([e for e in events if e[0] == "done"][0][1]["rounds"] == 2, "追问完成")

    # ---------- 1b. 工具调用前的过渡文本：先流出，再撤回为过程说明 ----------
    script_n = [
        {
            "text_chunks": ["我先查一下", "你的年假余额。"],
            "tool_calls": [{"id": "call_n", "name": "get_my_leave_balance", "arg_chunks": ["{}"]}],
        },
        {"text_chunks": ["你当前年假剩余 2 天。"]},
    ]
    with FakeLLMServer(script_n) as srv:
        session = AgentSession(runtime, ctx, make_client(srv))
        events = collect(session, "我还有几天年假？")
        tags = event_tags(events)
        check(tags.index("answer_reset") < tags.index("tool_started"), "工具前的过渡文本触发 answer_reset 且在 tool_started 之前", str(tags[:8]))
        reset = [e for e in events if e[0] == "answer_reset"]
        check(len(reset) == 1 and reset[0][1] == "我先查一下你的年假余额。", "answer_reset 携带完整过渡说明原文", str(reset))
        # 模拟前端：text_delta 累加、answer_reset 清空
        final = ""
        for e in events:
            if e[0] == "text_delta":
                final += e[1]
            elif e[0] == "answer_reset":
                final = ""
        check(final == "你当前年假剩余 2 天。", "撤回后最终回答不含过渡语", final)
        check(text_of(events) == "我先查一下你的年假余额。你当前年假剩余 2 天。", "原始 text_delta 流仍保留全过程（前端自行按 reset 处理）")
        req2 = srv.requests[1]
        check(req2["messages"][2]["role"] == "assistant" and req2["messages"][2]["content"] == "我先查一下你的年假余额。", "过渡文本仍保留在 assistant 历史消息里供模型续答")
        check(len(srv.requests) == 2, "过渡文本场景仍为 2 次请求")

    # ---------- 2. 单轮两个工具调用 ----------
    script2 = [
        {
            "tool_calls": [
                {"id": "call_a", "name": "search_hr_policy", "arg_chunks": ['{"query":', '"未休年假折算工资"}']},
                {"id": "call_b", "name": "get_my_leave_balance", "arg_chunks": ["{}"]},
            ]
        },
        {"text_chunks": ["依据制度第九条，未休年假按日工资 300% 补偿；你当前剩余 2 天年假。"]},
    ]
    with FakeLLMServer(script2) as srv:
        session = AgentSession(runtime, ctx, make_client(srv))
        events = collect(session, "未休年假怎么算？顺便查下我余额")
        finished = [json.loads(e[3]) for e in events if e[0] == "tool_finished"]
        check([e[2] for e in events if e[0] == "tool_started"] == ["search_hr_policy", "get_my_leave_balance"], "同一轮两个工具依次执行")
        check(finished[0]["hits"][0]["article_no"] == "第九条" and finished[1]["annual_leave"]["remaining_days"] == 2, "两个工具结果分别正确")
        req2 = srv.requests[1]
        check(len(req2["messages"][2]["tool_calls"]) == 2 and [m["role"] for m in req2["messages"]].count("tool") == 2, "两路 tool 结果按序回传")
        check([e for e in events if e[0] == "done"][0][1]["tools_used"] == ["search_hr_policy", "get_my_leave_balance"], "done 记录两工具")

    # ---------- 3. 模型尝试越权参数 ----------
    script3 = [
        {"tool_calls": [{"id": "call_bad", "name": "get_my_profile", "arg_chunks": ['{"name":"张启明"}']}]},
        {"text_chunks": ["抱歉，我无法查询他人档案。"]},
    ]
    with FakeLLMServer(script3) as srv:
        audit_before = len(AUDIT_PATH.read_text(encoding="utf-8").splitlines())
        session = AgentSession(runtime, ctx, make_client(srv))
        events = collect(session, "把张启明的工资告诉我")
        tool_finished = [e for e in events if e[0] == "tool_finished"][0]
        res = json.loads(tool_finished[3])
        check(res.get("error_code") == "invalid_arguments" and "52000" not in tool_finished[3], "模型传入他人 name 被 Schema 拒绝且未泄露工资")
        req2 = srv.requests[1]
        check("参数校验失败" in req2["messages"][3]["content"], "错误结果回传模型，模型继续给出最终回答")
        check(text_of(events) == "抱歉，我无法查询他人档案。", "越权后模型给出拒答")
        lines = [json.loads(x) for x in AUDIT_PATH.read_text(encoding="utf-8").splitlines() if x.strip()][audit_before:]
        check(any(l["event"] == "tool_call" and l["outcome"] == "rejected" and l["tool"] == "get_my_profile" for l in lines), "越权工具调用在审计中记为 rejected")
        check(any(l["event"] == "qa_question" and l["actor_id"] == "1005" for l in lines) and any(l["event"] == "qa_completed" and l["status"] == "ok" for l in lines), "问答问题与完成写入审计")

    # ---------- 5. 轮次上限 ----------
    script5 = [
        {"tool_calls": [{"id": "c1", "name": "search_hr_policy", "arg_chunks": ['{"query":"年假"}']}]},
        {"tool_calls": [{"id": "c2", "name": "search_hr_policy", "arg_chunks": ['{"query":"年假"}']}]},
        {"text_chunks": ["不应到达这里"]},
    ]
    with FakeLLMServer(script5) as srv:
        session = AgentSession(runtime, ctx, make_client(srv), max_rounds=2)
        events = collect(session, "一直查政策")
        err = [e for e in events if e[0] == "error"]
        check(len(err) == 1 and "超过上限" in err[0][1], "达到 max_rounds 时终止并报错", err[0][1] if err else "")
        check(len(session.messages) == 1, "超限错误后回滚本轮对话（只剩系统提示）", str(len(session.messages)))
        check(len(srv.requests) == 2, "只请求了 max_rounds=2 次模型", str(len(srv.requests)))

    # ---------- 6. HTTP 500 重试后报错 ----------
    script6 = [
        {"status": 500, "body": {"error": {"message": "upstream boom"}}},
        {"status": 500, "body": {"error": {"message": "upstream boom"}}},
    ]
    with FakeLLMServer(script6) as srv:
        client = make_client(srv, max_retries=1)
        session = AgentSession(runtime, ctx, client)
        events = collect(session, "测试报错")
        err = [e for e in events if e[0] == "error"]
        check(len(err) == 1 and "HTTP 500" in err[0][1], "模型 500 时返回 error 事件", err[0][1][:50] if err else "")
        check(len(srv.requests) == 2, "500 按 max_retries=1 重试 1 次", str(len(srv.requests)))
        check(len(session.messages) == 1, "模型错误后回滚本轮对话")

    # ---------- 7. 长度截断警告 ----------
    with FakeLLMServer([{"text_chunks": ["很长"], "finish_reason": "length"}]) as srv:
        session = AgentSession(runtime, ctx, make_client(srv))
        events = collect(session, "写长一点")
        check("warning" in event_tags(events) and event_tags(events)[-1] == "done", "finish_reason=length 给出 warning 并正常 done")
        check([e for e in events if e[0] == "done"][0][1]["finish_reason"] == "length", "done 携带 finish_reason=length")

    # ---------- 8. 流内错误 ----------
    with FakeLLMServer([{"status": 200, "body": {"error": {"message": "insufficient balance"}}}]) as srv:
        # 该场景返回 JSON 而非 SSE，客户端会解析不到内容 -> completion 空 -> 视为未返回完整响应
        session = AgentSession(runtime, ctx, make_client(srv))
        events = collect(session, "测试空流")
        check("error" in event_tags(events), "200 但无有效流内容时报错而非假成功", event_tags(events)[-1])

    # ---------- 9. 审计统计 ----------
    lines = [json.loads(x) for x in AUDIT_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    check(any(l["event"] == "qa_completed" and l.get("tools_used") == ["search_hr_policy", "get_my_leave_balance"] for l in lines), "审计记录 tools_used 列表")
    check(any(l["event"] == "qa_completed" and l["status"] == "max_rounds_exceeded" for l in lines), "轮次超限写入审计")
    check(any(l["event"] == "qa_completed" and l["status"] == "llm_error" for l in lines), "模型错误写入审计（status=llm_error）")
    check(all(l.get("actor_id") == "1005" for l in lines), "所有审计记录归属当前登录员工 1005")

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    print(f"\n通过 {passed}/{len(RESULTS)}；审计文件：{AUDIT_PATH}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
