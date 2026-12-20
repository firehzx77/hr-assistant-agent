"""工具实现：每个函数只通过 ctx.current_user 识别身份，不接收任何指定他人的参数。"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from audit import AuditLogger
from identity import SessionContext
from retrieval import PolicyRetriever

DAILY_WAGE_DIVISOR = Decimal("21.75")
ENCASH_TOTAL_RATE = Decimal("3")  # 300% 总额
ENCASH_EXTRA_RATE = Decimal("2")  # 其中额外支付 200%
SICK_LEAVE_ANNUAL_QUOTA = Decimal("12")  # 第十三条
PERSONAL_LEAVE_ANNUAL_QUOTA = Decimal("10")  # 第十五条


@dataclass
class ToolRuntime:
    directory: EmployeeDirectory
    retriever: PolicyRetriever
    audit: AuditLogger


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _num(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


def _err(code: str, message: str) -> dict:
    return {"error": message, "error_code": code}


def _remaining_annual_leave(user) -> Decimal:
    return user.annual_leave_days + user.annual_leave_carryover_days - user.annual_leave_used_days


def tool_search_hr_policy(runtime: ToolRuntime, ctx: SessionContext, query: str, top_k: int = 3) -> dict:
    hits = runtime.retriever.search(query, top_k=int(top_k))
    return {
        "query": query,
        "hits": [h.to_dict() for h in hits],
        "note": "回答政策问题时必须注明每条依据在 citation 字段中的条款出处；若条目为空，应说明制度中未查到相关条款。",
    }


def tool_get_my_profile(runtime: ToolRuntime, ctx: SessionContext) -> dict:
    user = ctx.current_user
    supervisor_name = None
    if user.supervisor_id:
        supervisor_name = runtime.directory.get(user.supervisor_id).name
    return {
        "employee_id": user.employee_id,
        "name": user.name,
        "department": user.department,
        "position": user.position,
        "level": user.level,
        "employment_status": user.employment_status,
        "hire_date": user.hire_date,
        "supervisor_name": supervisor_name,
        "monthly_basic_salary": _money(user.monthly_basic_salary),
    }


def tool_get_my_leave_balance(runtime: ToolRuntime, ctx: SessionContext) -> dict:
    user = ctx.current_user
    annual_remaining = _remaining_annual_leave(user)
    sick_remaining = max(Decimal("0"), SICK_LEAVE_ANNUAL_QUOTA - user.sick_leave_used_days)
    personal_remaining = max(Decimal("0"), PERSONAL_LEAVE_ANNUAL_QUOTA - user.personal_leave_used_days)
    notes = [
        "结转年假最多 5 天，须于次年 3 月 31 日前使用完毕，逾期作废（第八条）。",
        "病假每年带薪额度 12 天，不跨年结转（第十三条）；事假全年累计不超过 10 天且为无薪假（第十五条）。",
    ]
    if user.employment_status == "试用" or user.annual_leave_days == 0:
        notes.append("试用期员工不享受年休假（第四条）。")
    return {
        "employee_id": user.employee_id,
        "name": user.name,
        "annual_leave": {
            "entitled_days": _num(user.annual_leave_days),
            "carryover_days": _num(user.annual_leave_carryover_days),
            "used_days": _num(user.annual_leave_used_days),
            "remaining_days": _num(annual_remaining),
        },
        "sick_leave": {
            "annual_quota_days": _num(SICK_LEAVE_ANNUAL_QUOTA),
            "used_days": _num(user.sick_leave_used_days),
            "remaining_days": _num(sick_remaining),
        },
        "personal_leave": {
            "annual_quota_days": _num(PERSONAL_LEAVE_ANNUAL_QUOTA),
            "used_days": _num(user.personal_leave_used_days),
            "remaining_days": _num(personal_remaining),
        },
        "policy_refs": ["第四条 享受条件", "第五条 年假天数标准", "第八条 跨年结转", "第十三条 病假工资", "第十五条 事假"],
        "notes": notes,
    }


def tool_list_my_direct_reports(runtime: ToolRuntime, ctx: SessionContext) -> dict:
    user = ctx.current_user
    reports = runtime.directory.direct_reports(user.employee_id)
    if not reports:
        return _err("forbidden", "无权限或不存在直属下属：仅主管可查询直属下属，且只返回非敏感基本信息。")
    return {
        "direct_reports": [
            {
                "employee_id": r.employee_id,
                "name": r.name,
                "department": r.department,
                "position": r.position,
                "level": r.level,
                "employment_status": r.employment_status,
            }
            for r in reports
        ],
        "count": len(reports),
        "scope_note": "仅返回直属下属的非敏感基本信息（工号/姓名/部门/岗位/职级/在职状态），不含薪资与假期余额。",
    }


def tool_calc_my_leave_encashment(
    runtime: ToolRuntime, ctx: SessionContext, days_to_encash: float | int
) -> dict:
    user = ctx.current_user
    try:
        days = Decimal(str(days_to_encash))
    except Exception:
        return _err("invalid_argument", "days_to_encash 必须为数字。")
    if days <= 0:
        return _err("invalid_argument", "折算天数必须大于 0。")
    if (days * 2) % 1 != 0:
        return _err("invalid_argument", "折算天数须为 0.5 天的整数倍。")
    remaining = _remaining_annual_leave(user)
    if remaining <= 0:
        return _err("no_balance", "当前没有可用于折现的未休年假（试用期不享受年假或年假已休完，见第四、九条）。")
    if days > remaining:
        return _err(
            "insufficient_balance",
            f"折算天数 {_num(days)} 天超过当前未休年假剩余 {_num(remaining)} 天；政策第九条仅对未休年假天数补偿。",
        )

    daily_wage = user.monthly_basic_salary / DAILY_WAGE_DIVISOR
    total = daily_wage * days * ENCASH_TOTAL_RATE
    extra = daily_wage * days * ENCASH_EXTRA_RATE
    included = daily_wage * days
    return {
        "employee_id": user.employee_id,
        "name": user.name,
        "monthly_basic_salary": _money(user.monthly_basic_salary),
        "daily_wage": _money(daily_wage),
        "days_to_encash": _num(days),
        "compensation_total_300pct": _money(total),
        "extra_payment_200pct": _money(extra),
        "included_normal_100pct": _money(included),
        "remaining_annual_leave_days": _num(remaining),
        "rounding_note": "各分项按未舍入日工资计算后四舍五入到分；分项之和与总额可能相差 0.01 元。",
        "formula": "月基本工资 ÷ 21.75 × 天数 × 300%（其中额外支付 200%，已含正常工作期间 100%）",
        "policy_ref": "第九条 未休年假补偿（HR-POLICY-2026::第九条）",
    }
