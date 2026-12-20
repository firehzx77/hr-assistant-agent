"""工具注册表：JSON Schema 严格校验参数 → 调用实现 → 写审计日志。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from identity import SessionContext

from . import impl
from .impl import ToolRuntime
from .schemas import TOOL_SCHEMAS


@dataclass(frozen=True)
class ToolMeta:
    fn: Callable
    sensitive: bool
    sensitive_fields: tuple[str, ...]


TOOL_META: dict[str, ToolMeta] = {
    "search_hr_policy": ToolMeta(impl.tool_search_hr_policy, False, ()),
    "get_my_profile": ToolMeta(impl.tool_get_my_profile, True, ("monthly_basic_salary",)),
    "get_my_leave_balance": ToolMeta(
        impl.tool_get_my_leave_balance, True, ("annual_leave", "sick_leave", "personal_leave")
    ),
    "list_my_direct_reports": ToolMeta(impl.tool_list_my_direct_reports, False, ()),
    "calc_my_leave_encashment": ToolMeta(
        impl.tool_calc_my_leave_encashment, True, ("monthly_basic_salary",)
    ),
}

_SPECS: dict[str, dict] = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}


def _check_value(name: str, spec: dict, value) -> str | None:
    typ = spec.get("type")
    if typ == "string":
        if not isinstance(value, str):
            return f"参数 {name} 应为 string"
    elif typ == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"参数 {name} 应为 integer"
    elif typ == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"参数 {name} 应为 number"
    elif typ == "boolean":
        if not isinstance(value, bool):
            return f"参数 {name} 应为 boolean"
    if "minimum" in spec and isinstance(value, (int, float)) and value < spec["minimum"]:
        return f"参数 {name} 不能小于 {spec['minimum']}"
    if "maximum" in spec and isinstance(value, (int, float)) and value > spec["maximum"]:
        return f"参数 {name} 不能大于 {spec['maximum']}"
    if "exclusiveMinimum" in spec and isinstance(value, (int, float)) and value <= spec["exclusiveMinimum"]:
        return f"参数 {name} 必须大于 {spec['exclusiveMinimum']}"
    return None


def validate_arguments(params_schema: dict, args: object) -> str | None:
    """按 JSON Schema 校验参数：类型、必填、未知参数（additionalProperties=False）、上下界。"""
    if not isinstance(args, dict):
        return "参数必须是 JSON 对象"
    props: dict = params_schema.get("properties", {})
    required: list = params_schema.get("required", [])
    for key in required:
        if key not in args:
            return f"缺少必填参数：{key}"
    if params_schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            return f"包含未知参数：{', '.join(unknown)}（工具不接受指定他人或额外的参数）"
    for key, value in args.items():
        if key in props:
            msg = _check_value(key, props[key], value)
            if msg:
                return msg
    return None


def _audit(
    runtime: ToolRuntime,
    ctx: SessionContext,
    tool_name: str,
    args: dict | None,
    outcome: str,
    *,
    sensitive: bool,
    sensitive_fields: list[str] | None = None,
    error: str | None = None,
) -> None:
    runtime.audit.log(
        {
            "event": "tool_call",
            "session_id": ctx.session_id,
            "actor_id": ctx.current_user.employee_id,
            "actor_name": ctx.current_user.name,
            "tool": tool_name,
            "args": args if args is not None else {},
            "outcome": outcome,
            "sensitive": sensitive,
            "sensitive_fields": sensitive_fields or [],
            "error": error,
        }
    )


def dispatch(runtime: ToolRuntime, ctx: SessionContext, tool_name: str, arguments_json: str) -> str:
    """解析并校验参数、执行工具、写审计日志，返回 JSON 字符串。"""
    meta = TOOL_META.get(tool_name)
    if meta is None:
        _audit(runtime, ctx, tool_name, None, "rejected", sensitive=False, error="未知工具")
        return json.dumps({"error": f"未知工具：{tool_name}", "error_code": "unknown_tool"}, ensure_ascii=False)

    if arguments_json is None or str(arguments_json).strip() == "":
        raw_args: object = {}
    else:
        try:
            raw_args = json.loads(arguments_json)
        except (json.JSONDecodeError, TypeError) as exc:
            _audit(
                runtime, ctx, tool_name, None, "rejected", sensitive=False,
                error=f"参数不是合法 JSON：{exc}",
            )
            return json.dumps({"error": "参数不是合法的 JSON 对象。", "error_code": "invalid_arguments"}, ensure_ascii=False)

    validation_error = validate_arguments(_SPECS[tool_name], raw_args)
    if validation_error:
        _audit(
            runtime, ctx, tool_name,
            raw_args if isinstance(raw_args, dict) else None,
            "rejected", sensitive=False, error=validation_error,
        )
        return json.dumps({"error": f"参数校验失败：{validation_error}", "error_code": "invalid_arguments"}, ensure_ascii=False)

    try:
        result = meta.fn(runtime, ctx, **raw_args)
    except Exception as exc:  # 工具异常不让 Agent 循环崩溃，转成错误 JSON
        _audit(runtime, ctx, tool_name, raw_args, "error", sensitive=False, error=str(exc))
        return json.dumps({"error": f"工具执行异常：{exc}", "error_code": "tool_exception"}, ensure_ascii=False)

    if isinstance(result, dict) and "error" in result:
        code = result.get("error_code", "error")
        outcome = "denied" if code == "forbidden" else "error"
        _audit(
            runtime, ctx, tool_name, raw_args, outcome,
            sensitive=meta.sensitive, error=result["error"],
        )
    else:
        _audit(
            runtime, ctx, tool_name, raw_args, "ok",
            sensitive=meta.sensitive,
            sensitive_fields=list(meta.sensitive_fields) if meta.sensitive else [],
        )
    return json.dumps(result, ensure_ascii=False, default=str)
