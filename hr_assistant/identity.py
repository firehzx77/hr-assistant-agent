"""身份与员工目录：读取 data/employees_zh.csv，加载时校验数据一致性。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "employees_zh.csv"
DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "data" / "hr_policy_zh.md"

REQUIRED_COLUMNS = [
    "employee_id",
    "name",
    "department",
    "position",
    "level",
    "employment_status",
    "hire_date",
    "supervisor_id",
    "employee_annual_leave_days",
    "annual_leave_carryover_days",
    "annual_leave_used_days",
    "sick_leave_used_days",
    "personal_leave_used_days",
    "monthly_basic_salary",
]


class UnknownEmployeeError(LookupError):
    """按工号查不到员工时抛出。"""


@dataclass(frozen=True)
class Employee:
    employee_id: str
    name: str
    department: str
    position: str
    level: str
    employment_status: str
    hire_date: str
    supervisor_id: str | None
    annual_leave_days: Decimal
    annual_leave_carryover_days: Decimal
    annual_leave_used_days: Decimal
    sick_leave_used_days: Decimal
    personal_leave_used_days: Decimal
    monthly_basic_salary: Decimal


@dataclass(frozen=True)
class SessionContext:
    """服务端会话上下文：工具层只从这里取当前用户，绝不接受模型传入的身份参数。"""

    current_user: Employee
    session_id: str = "local"


def _dec(value: str, field: str, row_no: int) -> Decimal:
    try:
        d = Decimal(value.strip())
    except (InvalidOperation, AttributeError) as exc:
        raise ValueError(f"第 {row_no} 行字段 {field} 不是合法数值：{value!r}") from exc
    if d < 0:
        raise ValueError(f"第 {row_no} 行字段 {field} 不能为负数：{value!r}")
    return d


class EmployeeDirectory:
    def __init__(self, employees: list[Employee]) -> None:
        by_id: dict[str, Employee] = {}
        for emp in employees:
            if emp.employee_id in by_id:
                raise ValueError(f"员工工号重复：{emp.employee_id}")
            by_id[emp.employee_id] = emp
        for emp in employees:
            if emp.supervisor_id and emp.supervisor_id not in by_id:
                raise ValueError(f"员工 {emp.employee_id} 的上级 {emp.supervisor_id} 不存在")
            if emp.supervisor_id == emp.employee_id:
                raise ValueError(f"员工 {emp.employee_id} 不能把自己设为上级")
        self._by_id = by_id

    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_CSV_PATH) -> "EmployeeDirectory":
        path = Path(path)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"员工表为空：{path}")
            missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise ValueError(f"员工表缺少字段：{missing}")
            employees: list[Employee] = []
            for row_no, row in enumerate(reader, start=2):
                emp_id = (row["employee_id"] or "").strip()
                name = (row["name"] or "").strip()
                if not emp_id or not name:
                    raise ValueError(f"第 {row_no} 行缺少工号或姓名")
                employees.append(
                    Employee(
                        employee_id=emp_id,
                        name=name,
                        department=(row["department"] or "").strip(),
                        position=(row["position"] or "").strip(),
                        level=(row["level"] or "").strip(),
                        employment_status=(row["employment_status"] or "").strip(),
                        hire_date=(row["hire_date"] or "").strip(),
                        supervisor_id=(row["supervisor_id"] or "").strip() or None,
                        annual_leave_days=_dec(row["employee_annual_leave_days"], "employee_annual_leave_days", row_no),
                        annual_leave_carryover_days=_dec(row["annual_leave_carryover_days"], "annual_leave_carryover_days", row_no),
                        annual_leave_used_days=_dec(row["annual_leave_used_days"], "annual_leave_used_days", row_no),
                        sick_leave_used_days=_dec(row["sick_leave_used_days"], "sick_leave_used_days", row_no),
                        personal_leave_used_days=_dec(row["personal_leave_used_days"], "personal_leave_used_days", row_no),
                        monthly_basic_salary=_dec(row["monthly_basic_salary"], "monthly_basic_salary", row_no),
                    )
                )
        return cls(employees)

    def get(self, employee_id: str) -> Employee:
        emp = self._by_id.get(employee_id)
        if emp is None:
            raise UnknownEmployeeError(f"工号不存在：{employee_id}")
        return emp

    def list_all(self) -> list[Employee]:
        return list(self._by_id.values())

    def direct_reports(self, supervisor_id: str) -> list[Employee]:
        return [e for e in self._by_id.values() if e.supervisor_id == supervisor_id]

    def login_accounts(self) -> list[dict]:
        """登录选择器用的账号清单（仅展示身份，不含敏感字段）。"""
        return [
            {
                "employee_id": e.employee_id,
                "name": e.name,
                "department": e.department,
                "position": e.position,
            }
            for e in self._by_id.values()
        ]
