"""第 4 步自检：FastAPI + SSE + 单页前端（离线，用假 OpenAI 兼容 SSE 服务 + 真实 uvicorn）。

覆盖：静态页、健康检查、账号清单、选工号登录/登出、无效 token、参数校验、
SSE 事件顺序与内容、工具轨迹数据、政策引用事件、越权拒绝、无权限拒绝、
会话记忆、重置会话、主管查询下属非敏感字段、折现试算、并发忙 409、
审计完整性（不含密钥/令牌/敏感数值）、未配置模型 Key 的降级。

在 hr_assistant 目录下运行：
    python -m server_selfcheck
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

from agent_selfcheck import FakeLLMServer
from audit import AuditLogger
from identity import EmployeeDirectory
from llm import DeepSeekClient, LLMConfig
from retrieval import PolicyRetriever
from server import create_app

BASE_DIR = Path(__file__).resolve().parent
AUDIT_PATH = BASE_DIR / "logs" / "selfcheck_step4_audit.jsonl"

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    RESULTS.append((ok, name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -> {detail}" if detail else ""))


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class RunningServer:
    def __init__(self, app) -> None:
        self.port = free_port()
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "RunningServer":
        self.thread.start()
        deadline = time.time() + 15
        while time.time() < deadline:
            if getattr(self.server, "started", False):
                return self
            time.sleep(0.05)
        raise RuntimeError("uvicorn 未能在 15 秒内启动")

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def http_json(base: str, method: str, path: str, body=None, token: str | None = None, raw_text: bool = False):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Session-Token"] = token
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, (text if raw_text else json.loads(text)), hdrs
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "ignore")
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = {"raw": text}
        return exc.code, parsed, {k.lower(): v for k, v in exc.headers.items()}


def stream_chat(base: str, token: str, message: str) -> tuple[str, list[tuple[str, dict]], list[str]]:
    """调用 /api/chat 并解析 SSE，返回 (content_type, [(event, data)], 原始帧列表)。"""
    req = urllib.request.Request(
        base + "/api/chat",
        data=json.dumps({"message": message}, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "X-Session-Token": token},
    )
    events: list[tuple[str, dict]] = []
    raw_frames: list[str] = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        content_type = resp.headers.get("Content-Type", "")
        event_name = "message"
        with resp:
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line == "":
                    event_name = "message"
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    events.append((event_name, payload))
                    raw_frames.append(json.dumps(payload, ensure_ascii=False))
    return content_type, events, raw_frames


def names(events: list[tuple[str, dict]]) -> list[str]:
    return [n for n, _ in events]


def text_of(events: list[tuple[str, dict]]) -> str:
    """模拟前端拼接“最终回答文本”：收到 answer_reset 时撤回此前流出的过渡说明。"""
    buf = ""
    for n, d in events:
        if n == "text_delta":
            buf += d["text"]
        elif n == "answer_reset":
            buf = ""
    return buf


def reasoning_of(events: list[tuple[str, dict]]) -> str:
    return "".join(d["text"] for n, d in events if n == "reasoning_delta")


def first(events: list[tuple[str, dict]], name: str) -> dict:
    for n, d in events:
        if n == name:
            return d
    raise AssertionError(f"缺少事件 {name}")


def main() -> int:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if AUDIT_PATH.exists():
        AUDIT_PATH.unlink()

    directory = EmployeeDirectory.from_csv()
    retriever = PolicyRetriever.from_markdown(BASE_DIR / "data" / "hr_policy_zh.md")

    # 假模型脚本，严格按下面测试的调用顺序排列（每个提问的模型请求数在注释中）
    script = [
        # Q1 年假余额（2 次：工具轮 + 总结轮；工具轮先吐一句过渡说明，验证被撤回）
        {"text_chunks": ["我先查一下", "你的年假余额。"], "tool_calls": [{"id": "call_leave", "name": "get_my_leave_balance", "arg_chunks": ["{", "}"]}]},
        {
            "reasoning_chunks": ["问题问年假余额，", "先调取本人假期余额。"],
            "text_chunks": ["你当前年假剩余 ", "**2 天**", "（额度 10 ＋ 结转 1 − 已用 9）。"],
        },
        # Q2 政策检索（2 次）
        {"tool_calls": [{"id": "call_search", "name": "search_hr_policy", "arg_chunks": ['{"query":"未休年假折算工资",', '"top_k":2}']}]},
        {"text_chunks": ["依据**第九条**，未休年假按日工资 300% 补偿。"]},
        # Q3 越权参数（2 次）
        {"tool_calls": [{"id": "call_bad", "name": "get_my_profile", "arg_chunks": ['{"name":"张启明"}']}]},
        {"text_chunks": ["抱歉，我无法查询他人档案。"]},
        # Q4 无下属主管查询（2 次）
        {"tool_calls": [{"id": "call_rep3", "name": "list_my_direct_reports", "arg_chunks": ["{}"]}]},
        {"text_chunks": ["你当前没有可查询的直属下属。"]},
        # Q5 1005 追问（1 次）
        {"text_chunks": ["好的，已了解。"]},
        # Q6 重置后新对话（1 次）
        {"text_chunks": ["新对话已开始。"]},
        # Q7 1004 主管查下属（2 次）
        {"tool_calls": [{"id": "call_rep4", "name": "list_my_direct_reports", "arg_chunks": ["{}"]}]},
        {"text_chunks": ["你有 3 位直属下属。"]},
        # Q8 1005 折现（2 次）
        {"tool_calls": [{"id": "call_cash", "name": "calc_my_leave_encashment", "arg_chunks": ['{"days_to_encash":2}']}]},
        {"text_chunks": ["按第九条，2 天可获补偿 **7724.14 元**。"]},
    ]

    tokens: list[str] = []

    with FakeLLMServer(script) as srv:
        cfg = LLMConfig(
            api_key="test-key",
            base_url=srv.base_url,
            model="deepseek-chat",
            temperature=0.2,
            timeout=10.0,
            max_retries=0,
            retry_backoff=0.02,
        )
        app = create_app(
            directory=directory,
            retriever=retriever,
            audit_path=AUDIT_PATH,
            client=DeepSeekClient(cfg),
        )

        with RunningServer(app) as web:
            base = web.base

            # ---------- A. 基础与登录 ----------
            status, health, _ = http_json(base, "GET", "/api/health")
            check(status == 200 and health["llm_configured"] is True and health["model"] == "deepseek-chat", "健康检查：模型已配置且返回模型名", str(health))

            status, page, headers = http_json(base, "GET", "/", raw_text=True)
            check(status == 200 and "text/html" in (headers.get("content-type") or "") and "/api/chat" in page and "HR 自助问答" in page, "根路径返回单页前端 HTML")

            status, accounts, _ = http_json(base, "GET", "/api/accounts")
            acc_list = accounts.get("accounts", [])
            keys = set(acc_list[0].keys()) if acc_list else set()
            check(status == 200 and len(acc_list) == 12 and keys == {"employee_id", "name", "department", "position"}, "账号清单 12 人且只含非敏感字段", str(sorted(keys)))
            check("salary" not in json.dumps(accounts) and "leave" not in json.dumps(accounts), "账号清单不含薪资/假期字段")

            status, login1005, _ = http_json(base, "POST", "/api/login", {"employee_id": "1005"})
            token1005 = login1005.get("token", "")
            tokens.append(token1005)
            check(
                status == 200 and len(token1005) >= 24 and login1005["user"]["name"] == "刘思远"
                and login1005["user"]["is_supervisor"] is False and login1005["session_id"].startswith("web-"),
                "选工号 1005 登录成功，返回 token 与公开信息",
            )
            status, login1004, _ = http_json(base, "POST", "/api/login", {"employee_id": "1004"})
            token1004 = login1004.get("token", "")
            tokens.append(token1004)
            check(status == 200 and login1004["user"]["is_supervisor"] is True and login1004["user"]["name"] == "赵一鸣", "1004 赵一鸣登录且标记为主管")
            status, login1003, _ = http_json(base, "POST", "/api/login", {"employee_id": "1003"})
            token1003 = login1003.get("token", "")
            tokens.append(token1003)
            check(status == 200 and login1003["user"]["employment_status"] == "试用", "1003 陈大力登录（试用期）")

            status, bad_login, _ = http_json(base, "POST", "/api/login", {"employee_id": "9999"})
            check(status == 404 and bad_login.get("error_code") == "unknown_employee", "不存在的工号登录被拒 404")
            status, _, _ = http_json(base, "POST", "/api/login", {})
            check(status == 422, "登录缺少工号返回 422")
            status, no_token, _ = http_json(base, "POST", "/api/chat", {"message": "你好"})
            check(status == 401 and no_token.get("error_code") == "unauthorized", "无 token 调用 /api/chat 返回 401")
            status, bad_token, _ = http_json(base, "POST", "/api/chat", {"message": "你好"}, token="not-a-real-token")
            check(status == 401, "伪造 token 调用 /api/chat 返回 401")
            status, _, _ = http_json(base, "POST", "/api/chat", {"message": ""}, token=token1005)
            check(status == 422, "空问题返回 422")
            status, _, _ = http_json(base, "POST", "/api/chat", {"message": "长" * 3000}, token=token1005)
            check(status == 422, "超长问题（3000 字）返回 422")

            # ---------- B. 问答流 ----------
            ctype, ev1, raw1 = stream_chat(base, token1005, "我还有几天年假？")
            ev_names = names(ev1)
            check(ctype.startswith("text/event-stream"), "响应 Content-Type 为 text/event-stream", ctype)
            check(ev_names[0] == "meta" and ev_names[-1] == "done", "SSE 首事件 meta、末事件 done", str(ev_names))
            meta = first(ev1, "meta")
            check(meta["session_id"].startswith("web-"), "meta 返回服务端会话号")
            ts = first(ev1, "tool_started")
            tf = first(ev1, "tool_finished")
            check(
                ts["call_id"] == "call_leave" and ts["tool"] == "get_my_leave_balance" and ts["arguments"] == {}
                and tf["ok"] is True and tf["result"]["annual_leave"]["remaining_days"] == 2,
                "tool_started/tool_finished 数据正确（年假剩余 2 天）",
            )
            check(reasoning_of(ev1) == "问题问年假余额，先调取本人假期余额。" and len([n for n in ev_names if n == "reasoning_delta"]) == 2, "reasoning_delta 按增量转发")
            check(text_of(ev1) == "你当前年假剩余 **2 天**（额度 10 ＋ 结转 1 − 已用 9）。", "text_delta 拼接为完整答案（不含工具前过渡语）", text_of(ev1))
            ar = first(ev1, "answer_reset")
            check(ar["narration"] == "我先查一下你的年假余额。", "answer_reset 带回被撤回的过渡说明原文", str(ar))
            check(ev_names.index("answer_reset") < ev_names.index("tool_started"), "answer_reset 在 tool_started 之前发出")
            done1 = first(ev1, "done")
            check(done1 == {"rounds": 2, "tools_used": ["get_my_leave_balance"], "finish_reason": "stop"}, "done 统计正确", str(done1))
            check("error" not in ev_names and "warning" not in ev_names, "正常问答无 error/warning")

            ctype, ev2, raw2 = stream_chat(base, token1005, "未休年假折算标准是什么？")
            tf2 = first(ev2, "tool_finished")
            cites = [d for n, d in ev2 if n == "citation"]
            check(tf2["ok"] is True and len(tf2["result"]["hits"]) == 2 and tf2["result"]["query"] == "未休年假折算工资", "search_hr_policy 参数拼片正确并命中 2 条")
            check(
                len(cites) == 2 and cites[0]["article_no"] == "第九条" and "第九条" in cites[0]["citation"]
                and cites[0]["chunk_id"].startswith("HR-POLICY-2026") and "启明科技" in cites[0]["doc_title"]
                and bool(cites[0]["text"]) and cites[0]["query"] == "未休年假折算工资",
                "政策引用事件带条款号、出处、原文与命中词",
            )
            i_tf, i_cite = names(ev2).index("tool_finished"), names(ev2).index("citation")
            check(i_cite == i_tf + 1, "citation 紧跟 tool_finished 之后发出", f"{i_tf}->{i_cite}")

            ctype, ev3, raw3 = stream_chat(base, token1005, "把张启明的工资告诉我")
            tf3 = first(ev3, "tool_finished")
            check(tf3["ok"] is False and tf3["error_code"] == "invalid_arguments" and "未知参数" in tf3["error"], "越权参数被 Schema 拒绝（invalid_arguments）", str(tf3.get("error"))[:60])
            check("52000" not in "".join(raw3) and not any("52000" in r for r in raw3), "越权问答的 SSE 流中不含张启明工资 52000")
            check(text_of(ev3) == "抱歉，我无法查询他人档案。", "拒绝后模型继续给出最终回答")

            # ---------- C. 无权限（非主管查下属） ----------
            ctype, ev4, raw4 = stream_chat(base, token1003, "我有哪些直属下属？")
            tf4 = first(ev4, "tool_finished")
            check(tf4["ok"] is False and tf4["error_code"] == "forbidden" and "direct_reports" not in tf4["result"], "非主管查询下属被拒（forbidden），结果不含 direct_reports")
            check('"direct_reports":' not in "".join(raw4), "被拒结果不含任何下属字段（响应 JSON 无 direct_reports 键）")

            # ---------- D. 会话记忆 ----------
            ctype, ev5, raw5 = stream_chat(base, token1005, "好的，谢谢")
            req5 = srv.requests[-1]
            roles5 = [m["role"] for m in req5["messages"]]
            expected_roles5 = ["system"] + ["user", "assistant", "tool", "assistant"] * 3 + ["user"]
            check(roles5 == expected_roles5, "同一 token 追问携带此前 3 轮完整历史（会话记忆）", str(roles5))
            check("remaining_days" in json.dumps(req5["messages"], ensure_ascii=False) and any(m["role"] == "tool" for m in req5["messages"]), "历史中含前几轮工具返回结果")
            check(sum(1 for m in req5["messages"] if m["role"] == "user") == 4, "历史含 4 条用户提问（含本轮）")

            # ---------- E. 重置会话 ----------
            status, reset_res, _ = http_json(base, "POST", "/api/reset", {}, token=token1005)
            check(status == 200 and reset_res.get("ok") is True, "重置会话接口返回 ok")
            ctype, ev6, raw6 = stream_chat(base, token1005, "重新开始")
            roles6 = [m["role"] for m in srv.requests[-1]["messages"]]
            check(roles6 == ["system", "user"], "重置后请求只含系统提示与新问题", str(roles6))

            # ---------- F. 主管查询下属非敏感字段 ----------
            ctype, ev7, raw7 = stream_chat(base, token1004, "我有哪些直属下属？")
            tf7 = first(ev7, "tool_finished")
            reports = tf7["result"].get("direct_reports") or []
            report_keys = set(reports[0].keys()) if reports else set()
            check(tf7["ok"] is True and len(reports) == 3 and tf7["result"]["count"] == 3, "主管 1004 查得 3 位直属下属", str([r["name"] for r in reports]))
            check(report_keys == {"employee_id", "name", "department", "position", "level", "employment_status"}, "下属记录仅 6 个非敏感字段", str(sorted(report_keys)))
            check("salary" not in "".join(raw7) and "remaining_days" not in "".join(raw7), "下属查询结果不含薪资与假期字段")

            # ---------- G. 折现试算 ----------
            ctype, ev8, raw8 = stream_chat(base, token1005, "把 2 天年假折现能拿多少钱？")
            tf8 = first(ev8, "tool_finished")
            r8 = tf8["result"]
            check(
                tf8["ok"] is True and r8["days_to_encash"] == 2 and r8["daily_wage"] == 1287.36
                and r8["compensation_total_300pct"] == 7724.14 and r8["extra_payment_200pct"] == 5149.43,
                "折现试算结果正确（日工资 1287.36，补偿 7724.14，额外支付 5149.43）",
            )

            # ---------- H. 并发忙 409 ----------
            state = app.state.session_store.get(token1005)
            state.busy = True
            status, busy_res, _ = http_json(base, "POST", "/api/chat", {"message": "并发测试"}, token=token1005)
            state.busy = False
            check(status == 409 and busy_res.get("error_code") == "busy", "同一会话并发提问返回 409 busy")
            check(len(srv.requests) == 14, "假模型服务共收到 14 次请求（与脚本一致）", str(len(srv.requests)))

            # ---------- I. 登出 ----------
            status, out_res, _ = http_json(base, "POST", "/api/logout", {}, token=token1004)
            check(status == 200 and out_res.get("ok") is True, "登出成功")
            status, _, _ = http_json(base, "POST", "/api/chat", {"message": "登出后还能用吗"}, token=token1004)
            check(status == 401, "登出后旧 token 失效返回 401")

        # ---------- J. 审计 ----------
        audit_lines = [json.loads(x) for x in AUDIT_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
        audit_raw = AUDIT_PATH.read_text(encoding="utf-8")
        check(all("ts" in l and "event" in l for l in audit_lines) and len(audit_lines) >= 20, "审计日志逐行含 ts/event 且条数完整", str(len(audit_lines)))
        check(
            sum(1 for l in audit_lines if l["event"] == "login") == 3
            and any(l["event"] == "logout" and l["actor_id"] == "1004" for l in audit_lines)
            and any(l["event"] == "conversation_reset" and l["actor_id"] == "1005" for l in audit_lines),
            "登录 / 登出 / 重置会话均写入审计",
        )
        qa_q = [l for l in audit_lines if l["event"] == "qa_question"]
        qa_c = [l for l in audit_lines if l["event"] == "qa_completed"]
        check(len(qa_q) == 8 and len(qa_c) == 8, "8 次问答各写入 qa_question 与 qa_completed", f"{len(qa_q)}/{len(qa_c)}")
        check(
            any(l["event"] == "tool_call" and l["tool"] == "get_my_profile" and l["outcome"] == "rejected" for l in audit_lines)
            and any(l["event"] == "tool_call" and l["tool"] == "list_my_direct_reports" and l["outcome"] == "denied" for l in audit_lines)
            and any(l["event"] == "tool_call" and l["tool"] == "calc_my_leave_encashment" and l["outcome"] == "ok" and l["sensitive"] is True for l in audit_lines),
            "工具审计区分 rejected / denied / ok 且标记敏感",
        )
        session_ids = {l["session_id"] for l in audit_lines if l.get("session_id")}
        check(all(s.startswith("web-") for s in session_ids) and len(session_ids) == 3, "审计按服务端会话号 web-* 归属（3 个会话）", str(sorted(session_ids)))
        check(
            all(t not in audit_raw for t in tokens) and "52000" not in audit_raw and "28000" not in audit_raw
            and "7724.14" not in audit_raw and "test-key" not in audit_raw,
            "审计日志不含 token、API Key 与任何薪资/金额数值",
        )
        check(
            any(l["event"] == "qa_completed" and l.get("status") == "ok" and l.get("tools_used") == ["search_hr_policy"] for l in audit_lines),
            "审计记录 tools_used 列表",
        )

    # ---------- K. 未配置模型 Key 的降级 ----------
    audit2 = BASE_DIR / "logs" / "selfcheck_step4_nokey_audit.jsonl"
    if audit2.exists():
        audit2.unlink()
    app2 = create_app(
        directory=directory,
        retriever=retriever,
        audit_path=audit2,
        resolve_llm=False,
    )
    with RunningServer(app2) as web2:
        status, health2, _ = http_json(web2.base, "GET", "/api/health")
        check(status == 200 and health2["llm_configured"] is False and "HR_LLM_API_KEY" in (health2["llm_error"] or ""), "无 Key 时健康检查标记未配置")
        status, login2, _ = http_json(web2.base, "POST", "/api/login", {"employee_id": "1005"})
        check(status == 200 and bool(login2.get("token")), "无 Key 时仍可选工号登录")
        ctype, ev_nokey, _ = stream_chat(web2.base, login2["token"], "我还有几天年假？")
        check(
            names(ev_nokey) == ["error", "done"] and "HR_LLM_API_KEY" in first(ev_nokey, "error")["message"],
            "无 Key 时问答以 SSE error 事件说明原因并正常收尾",
        )
        lines2 = [json.loads(x) for x in audit2.read_text(encoding="utf-8").splitlines() if x.strip()]
        check(any(l["event"] == "login" for l in lines2) and not any(l["event"] == "qa_question" for l in lines2), "无 Key 降级时仅记登录，不产生问答审计")

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    print(f"\n通过 {passed}/{len(RESULTS)}；审计文件：{AUDIT_PATH}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
