"""DeepSeek 真实联调冒烟（需 hr_assistant/.env 已填 HR_LLM_API_KEY）。

在 hr_assistant 目录下运行：
    python -m livecheck
以员工 1005 刘思远身份连续问 3 个典型问题，打印工具调用、结果摘要与最终回答。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agent import AgentSession
from audit import AuditLogger
from identity import EmployeeDirectory, SessionContext
from llm import DeepSeekClient, LLMConfig, LLMError
from retrieval import PolicyRetriever
from tools import ToolRuntime

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS = [
    "我今年还有几天年假？",
    "未休年假折现的补偿标准是什么？",
    "如果我按现在剩余的未休年假全部折现，能拿到多少钱？",
]


def main() -> int:
    try:
        config = LLMConfig.from_env()
    except LLMError as exc:
        print(f"[跳过] {exc}")
        return 2

    directory = EmployeeDirectory.from_csv()
    retriever = PolicyRetriever.from_markdown(BASE_DIR / "data" / "hr_policy_zh.md")
    runtime = ToolRuntime(directory=directory, retriever=retriever, audit=AuditLogger())
    ctx = SessionContext(current_user=directory.get("1005"), session_id="livecheck-1005")
    session = AgentSession(runtime, ctx, DeepSeekClient(config))

    ok = True
    for q in QUESTIONS:
        print("=" * 72)
        print(f"Q: {q}")
        answer = ""
        tools: list[str] = []
        reasoning = 0
        done = None
        for ev in session.ask(q):
            tag = ev[0]
            if tag == "text_delta":
                answer += ev[1]
            elif tag == "reasoning_delta":
                reasoning += len(ev[1])
            elif tag == "tool_started":
                print(f"  -> 调用工具 {ev[2]} {ev[3][:120]}")
            elif tag == "tool_finished":
                try:
                    pretty = json.dumps(json.loads(ev[3]), ensure_ascii=False)
                except Exception:
                    pretty = ev[3]
                print(f"  <- 工具结果 {pretty[:200]}{'…' if len(pretty) > 200 else ''}")
            elif tag in ("warning", "error"):
                print(f"  [{tag}] {ev[1]}")
                if tag == "error":
                    ok = False
            elif tag == "done":
                done = ev[1]
                tools = ev[1]["tools_used"]
        print(f"A: {answer.strip()}")
        print(f"   [轮次 {done['rounds'] if done else '-'} · 工具 {tools or '无'} · 思考字数 {reasoning}]")
        if done is None:
            ok = False
    print("=" * 72)
    print("livecheck:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
