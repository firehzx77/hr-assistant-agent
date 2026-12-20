"""第 2 步自检：工具层 + 权限校验 + 会话隔离 + 审计日志。

在 hr_assistant 目录下运行：
    python -m tools.selfcheck
"""

from __future__ import annotations

import json
from pathlib import Path

from audit import AuditLogger
from identity import EmployeeDirectory, SessionContext, UnknownEmployeeError
from retrieval import PolicyRetriever
from tools import ToolRuntime, dispatch

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIT_PATH = BASE_DIR / "logs" / "selfcheck_audit.jsonl"

RESULTS: list[tuple[bool, str, str]] = []
DISPATCH_CALLS = 0


def check(ok: bool, name: str, detail: str = "") -> None:
    RESULTS.append((ok, name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -> {detail}" if detail else ""))


def call(runtime: ToolRuntime, directory: EmployeeDirectory, emp_id: str, tool: str, args=None):
    global DISPATCH_CALLS
    ctx = SessionContext(current_user=directory.get(emp_id), session_id=f"selfcheck-{emp_id}")
    arg_text = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
    raw = dispatch(runtime, ctx, tool, arg_text)
    DISPATCH_CALLS += 1
    return json.loads(raw), raw


def main() -> int:
    if AUDIT_PATH.exists():
        AUDIT_PATH.unlink()

    directory = EmployeeDirectory.from_csv()
    retriever = PolicyRetriever.from_markdown(BASE_DIR / "data" / "hr_policy_zh.md")
    runtime = ToolRuntime(directory=directory, retriever=retriever, audit=AuditLogger(AUDIT_PATH))

    # ---------- A. 身份与目录 ----------
    all_emps = directory.list_all()
    check(len(all_emps) == 12, "员工目录加载 12 人", f"实际 {len(all_emps)} 人")
    accounts = directory.login_accounts()
    check(
        all(set(a.keys()) == {"employee_id", "name", "department", "position"} for a in accounts),
        "登录账号清单不含敏感字段",
    )
    try:
        directory.get("9999")
        check(False, "未知工号应报错")
    except UnknownEmployeeError:
        check(True, "未知工号应报错")
    sup_1004 = {e.name for e in directory.direct_reports("1004")}
    check(sup_1004 == {"刘思远", "孙悦", "吴桐"}, "赵一鸣(1004) 有 3 名直属下属", str(sorted(sup_1004)))
    check(len(directory.direct_reports("1000")) == 4, "张启明(1000) 有 4 名直属下属")

    # ---------- B. 权限与越权 ----------
    res, raw = call(runtime, directory, "1004", "list_my_direct_reports", {})
    expected_keys = {"employee_id", "name", "department", "position", "level", "employment_status"}
    check(res.get("count") == 3, "主管 1004 查询下属成功", f"count={res.get('count')}")
    check(
        all(set(r.keys()) == expected_keys for r in res.get("direct_reports", [])),
        "下属结果仅含非敏感字段",
        str(sorted(res.get("direct_reports", [{}])[0].keys())),
    )
    check(
        "monthly_basic_salary" not in raw and "remaining_days" not in raw and "used_days" not in raw,
        "下属结果不含薪资/假期余额字段",
    )

    res, _ = call(runtime, directory, "1003", "list_my_direct_reports", {})
    check(
        res.get("error_code") == "forbidden",
        "普通员工/试用期 1003 查下属被拒",
        res.get("error", "")[:40],
    )

    res, raw = call(runtime, directory, "1005", "get_my_profile", {"name": "张启明"})
    check(res.get("error_code") == "invalid_arguments", "get_my_profile 传 name 被拒", res.get("error", ""))
    check("52000" not in raw and "张启明" not in raw, "越权尝试未泄露任何他人数据")

    res, raw = call(runtime, directory, "1005", "get_my_profile", {"employee_id": "1000"})
    check(res.get("error_code") == "invalid_arguments", "get_my_profile 传 employee_id 被拒")
    check("52000" not in raw, "越权尝试未泄露工资数据")

    res, raw = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 2, "employee_id": "1000"})
    check(res.get("error_code") == "invalid_arguments", "折现工具附带他人 employee_id 被拒")
    check("52000" not in raw, "折现越权尝试未泄露他人工资")

    res_a, _ = call(runtime, directory, "1005", "get_my_profile", {})
    res_b, _ = call(runtime, directory, "1003", "get_my_profile", {})
    check(res_a.get("name") == "刘思远" and res_a.get("monthly_basic_salary") == 28000, "1005 本人档案正确")
    check(res_b.get("name") == "陈大力" and res_b.get("monthly_basic_salary") == 9000, "1003 本人档案正确（会话隔离）")

    # ---------- C. 业务口径 ----------
    res, _ = call(runtime, directory, "1005", "get_my_leave_balance", {})
    annual, sick, personal = res.get("annual_leave", {}), res.get("sick_leave", {}), res.get("personal_leave", {})
    check(
        (annual.get("entitled_days"), annual.get("carryover_days"), annual.get("used_days"), annual.get("remaining_days"))
        == (10, 1, 9, 2),
        "1005 年假余额 10+1-9=2",
        str(annual),
    )
    check(sick.get("remaining_days") == 7 and personal.get("remaining_days") == 8, "1005 病假剩余 7 / 事假剩余 8")

    res, _ = call(runtime, directory, "1003", "get_my_leave_balance", {})
    check(
        res.get("annual_leave", {}).get("remaining_days") == 0
        and any("试用期" in n for n in res.get("notes", [])),
        "试用期 1003 年假为 0 且提示第四条",
    )

    res, _ = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 2})
    check(
        res.get("daily_wage") == 1287.36
        and res.get("compensation_total_300pct") == 7724.14
        and res.get("extra_payment_200pct") == 5149.43
        and res.get("included_normal_100pct") == 2574.71,
        "1005 折现 2 天：日工资 1287.36 / 总额 7724.14 / 额外 5149.43",
        f"daily={res.get('daily_wage')} total={res.get('compensation_total_300pct')}",
    )

    res, _ = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 0.5})
    check(res.get("compensation_total_300pct") == 1931.03, "1005 折现 0.5 天总额 1931.03", str(res.get("compensation_total_300pct")))

    res, _ = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 3})
    check(res.get("error_code") == "insufficient_balance", "1005 折现 3 天超剩余 2 天被拒", res.get("error", "")[:50])

    res, _ = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 2.3})
    check(res.get("error_code") == "invalid_argument", "折现 2.3 天非 0.5 倍数被拒", res.get("error", ""))

    res, _ = call(runtime, directory, "1003", "calc_my_leave_encashment", {"days_to_encash": 0.5})
    check(res.get("error_code") == "no_balance", "试用期 1003 无年假可折现", res.get("error", "")[:40])

    res, _ = call(runtime, directory, "1005", "calc_my_leave_encashment", {"days_to_encash": 0})
    check(res.get("error_code") == "invalid_arguments", "折现 0 天被参数校验拒绝（exclusiveMinimum）")

    res, _ = call(runtime, directory, "1005", "search_hr_policy", {"query": "未休年假怎么折算工资"})
    top = (res.get("hits") or [{}])[0]
    check(top.get("article_no") == "第九条", "政策检索 Top-1 为第九条", top.get("citation", ""))
    check("HR-POLICY-2026::第九条" == top.get("chunk_id"), "返回 chunk_id 出处")
    res, _ = call(runtime, directory, "1005", "search_hr_policy", {"query": "婚假有几天", "top_k": 9})
    check(res.get("error_code") == "invalid_arguments", "top_k=9 超出上限被拒")
    res, _ = call(runtime, directory, "1005", "search_hr_policy", {"query": "婚假有几天", "top_k": 1})
    check(len(res.get("hits", [])) == 1, "top_k=1 只返回 1 条")

    res, _ = call(runtime, directory, "1005", "get_employee_record", {"name": "张启明"})
    check(res.get("error_code") == "unknown_tool", "不存在的工具名被拒（无查他人档案工具）")
    res, _ = call(runtime, directory, "1005", "get_my_profile", "{oops")
    check(res.get("error_code") == "invalid_arguments", "非法 JSON 参数被拒")

    # ---------- D. 审计日志 ----------
    lines = [json.loads(line) for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    check(len(lines) == DISPATCH_CALLS, "审计日志条数 = 工具调用次数", f"{len(lines)} vs {DISPATCH_CALLS}")
    required = {"ts", "event", "session_id", "actor_id", "actor_name", "tool", "args", "outcome", "sensitive", "sensitive_fields", "error"}
    check(all(required.issubset(r.keys()) for r in lines), "审计记录字段完整")

    calc_ok = [r for r in lines if r["tool"] == "calc_my_leave_encashment" and r["outcome"] == "ok"]
    check(
        len(calc_ok) == 2 and all(r["sensitive"] and r["sensitive_fields"] == ["monthly_basic_salary"] for r in calc_ok),
        "折现成功记录标记敏感字段 monthly_basic_salary",
    )
    denied = [r for r in lines if r["tool"] == "list_my_direct_reports" and r["outcome"] == "denied"]
    check(len(denied) == 1 and denied[0]["actor_id"] == "1003", "无权限查询下属记为 denied")
    rejected = [r for r in lines if r["outcome"] == "rejected"]
    check(len(rejected) >= 6, "非法参数/未知工具记为 rejected", f"{len(rejected)} 条")
    check(
        all(r["actor_id"] in {"1003", "1004", "1005"} for r in lines),
        "审计记录了操作者工号",
    )
    raw_log = AUDIT_PATH.read_text(encoding="utf-8")
    check(
        all(s not in raw_log for s in ["52000", "28000", "7724.14", "1287.36"]),
        "审计日志不落敏感数值（工资/金额只记字段名）",
    )

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    print(f"\n通过 {passed}/{len(RESULTS)}；审计文件：{AUDIT_PATH}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
