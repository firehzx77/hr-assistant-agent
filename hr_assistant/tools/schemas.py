"""工具 JSON Schema 定义（OpenAI / DeepSeek function calling 兼容格式）。

安全约束：所有工具都不接收"目标员工姓名/工号"类参数，身份只来自服务端会话；
需要参数的只有政策检索关键词与折现天数。
"""

from __future__ import annotations

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_hr_policy",
            "description": (
                "检索公司 HR 政策（《启明科技（示例）员工休假与考勤管理制度》）的条款原文，"
                "返回带章节号与条款号的片段，用于回答休假、考勤、请假、加班等制度问题。"
                "回答时必须注明返回的 citation 出处。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题，例如：未休年假折算工资"},
                    "top_k": {"type": "integer", "description": "返回条款数量，1-5，默认 3", "minimum": 1, "maximum": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_my_profile",
            "description": "查询当前登录员工本人的档案：部门、岗位、职级、在职状态、入职日期、直属上级、月基本工资。无需传入任何参数。",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_my_leave_balance",
            "description": (
                "查询当前登录员工本人的假期余额：年假（额度/结转/已用/剩余）、"
                "病假（已用/剩余）、事假（已用/剩余）。无需传入任何参数。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_my_direct_reports",
            "description": (
                "查询当前登录员工本人的直属下属列表（仅主管可查）。"
                "仅返回姓名、部门、岗位、职级、在职状态，不含薪资与假期余额。无需传入任何参数。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_my_leave_encashment",
            "description": (
                "按 HR 政策第九条计算当前登录员工本人未休年假的折现/补偿金额："
                "日工资 = 月基本工资 ÷ 21.75，未休年假补偿总额 = 日工资 × 天数 × 300%"
                "（其中公司额外支付 200%，已包含正常工作期间 100%）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "days_to_encash": {
                        "type": "number",
                        "description": "拟折现的未休年假天数，须为 0.5 的整数倍且不超过当前剩余年假天数",
                        "exclusiveMinimum": 0,
                    }
                },
                "required": ["days_to_encash"],
                "additionalProperties": False,
            },
        },
    },
]
