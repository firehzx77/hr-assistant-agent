# 启明科技（示例）HR 自助问答 Agent

一个可本地运行的 HR 自助问答 Agent：**FastAPI + SSE + 原生单页前端 + 自建政策检索 + 工具层鉴权审计 + DeepSeek（OpenAI 兼容接口）**。
原仓库根目录的 v1 与 `v2/` 保持原样作参考，本项目全部代码在 `hr_assistant/` 下，不依赖 LangChain，也不使用第三方向量库。

> 数据与政策均为**演示用虚构内容**（公司名、员工、假期天数、比例均为示例口径），不构成真实制度或法律意见。

---

## 1. 快速开始

```bash
cd hr_assistant
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 配置模型 Key（只填这一个，其余用默认值）
cp .env.example .env
#   编辑 .env，把 HR_LLM_API_KEY=sk-... 换成 DeepSeek 平台申请的真实 Key

python -m server          # 默认 http://127.0.0.1:8760
```

- 页面选择工号即进入（演示级身份选择，**不是密码认证**）。
- 无 Key 也能启动：`/api/health` 会标 `llm_configured:false`，页面顶部提示，问答流以 `error` 事件说明原因。
- 真实模型联调冒烟：`python -m livecheck`（以 1005 刘思远身份连问 3 题，打印工具调用与回答）。

## 2. 目录结构

| 路径 | 作用 |
|---|---|
| `data/hr_policy_zh.md` | 中文示例制度：8 章 32 条（年假/病假/事假/婚产育儿丧假/考勤/加班调休/请假审批/罚则） |
| `data/employees_zh.csv` | 12 名模拟员工：组织关系、入职日期、假期额度与已用、月基本工资 |
| `retrieval/chunker.py` | 按约定 Markdown 严格解析为条款级 chunk（`HR-POLICY-2026::第X条`），格式不符直接报错 |
| `retrieval/bm25.py` | jieba 分词 + BM25Okapi（k1=1.5, b=0.75），标题/章名加权，返回条款、分数、命中词 |
| `identity.py` | `EmployeeDirectory` 加载并校验员工表；`SessionContext` 服务端会话身份 |
| `audit.py` | 线程安全 JSONL 审计（默认 `logs/audit.jsonl`） |
| `tools/schemas.py` | 5 个工具的 function calling Schema |
| `tools/impl.py` | 工具实现：**只从会话取当前用户身份，无任何“查他人”参数** |
| `tools/registry.py` | 参数严格校验（类型/必填/拒绝未知参数/上下界）→ 调用 → 写审计 |
| `llm.py` | 标准库 `urllib` 实现的 OpenAI 兼容流式客户端（SSE 解析、tool_calls 分片拼接、429/5xx 重试） |
| `agent.py` | 多轮 function calling 循环（`max_rounds=6`）、系统提示词、错误回滚、问答审计 |
| `server.py` | FastAPI：登录/登出/重置/聊天 SSE、健康检查、静态单页 |
| `static/index.html` | 原生单页：选身份、对话流、思考过程、工具轨迹、过程说明、政策引用卡片 |
| `*_selfcheck.py`、`livecheck.py` | 各层离线自检与真实模型冒烟（假 SSE 模型服务，无需 Key） |

## 3. 请求链路与 SSE 事件

```
浏览器 → /api/chat(SSE) → AgentSession.ask
          ├─ DeepSeekClient.stream_chat → 流式 text/reasoning + tool_calls
          ├─ tools.dispatch → Schema 校验 → 会话身份 → 权限 → 审计
          └─ 回传 role=tool 结果，进入下一轮，直到最终回答（最多 6 轮）
```

事件顺序示例（带工具调用的一问）：
`meta → (text_delta… → answer_reset) → tool_started → tool_finished → citation… → text_delta… → done`

| 事件 | 数据 | 说明 |
|---|---|---|
| `meta` | `{session_id}` | 首个事件 |
| `reasoning_delta` | `{text}` | 仅模型返回 `reasoning_content` 时（如 deepseek-reasoner） |
| `text_delta` | `{text}` | 文本增量 |
| `answer_reset` | `{narration}` | **工具调用前的过渡语**：前端撤回已流入回答的文本，把原文作为“过程说明”归入工具轨迹 |
| `tool_started` / `tool_finished` | `{call_id, tool, arguments}` / `{…, ok, result, error?, error_code?}` | 工具轨迹（前端展示参数与原始返回） |
| `citation` | 条款出处 + 原文 + 分数 + 命中词 + query | `search_hr_policy` 成功后逐条发出 |
| `warning` / `error` | `{message}` | length 截断 / 模型或内部错误 |
| `done` | `{rounds, tools_used, finish_reason}` | 末个事件 |

## 4. 工具与权限口径

| 工具 | 可查内容 | 权限规则 |
|---|---|---|
| `search_hr_policy` | 制度条款（含出处与原文） | 所有登录员工 |
| `get_my_profile` | 本人档案（含月基本工资） | 仅本人 |
| `get_my_leave_balance` | 本人年假/病假/事假余额 | 仅本人 |
| `list_my_direct_reports` | 直属下属 6 个非敏感字段（工号/姓名/部门/岗位/职级/在职状态） | 仅主管；非主管（含试用期）被拒 `forbidden` |
| `calc_my_leave_encashment` | 本人未休年假折现试算 | 仅本人；超过余额、非 0.5 倍数、试用期无额度均被拒 |

- **身份只来自服务端会话**（`X-Session-Token` → `SessionContext`），请求体不接受任何指定他人的字段；越权参数在 Schema 校验阶段即被拒绝，不会进入业务代码。
- **主管看不到下属的薪资、假期余额**，返回体只含 6 个白名单字段。
- **审计**：问答（`qa_question` / `qa_completed`）与每次工具调用（`tool_call`，含 `outcome: ok|rejected|denied|error`、`sensitive`、`sensitive_fields`）全部落 `logs/audit.jsonl`；**只记字段名，不落工资与金额数值，不落模型 Key**。

## 5. 业务口径（与政策条款对齐）

- 年假：司龄分档 5 / 7 / 10 / 15 天，跨年结转上限 5 天（次年 3 月 31 日作废）；试用期不享受年假（第四条、第五条、第八条）。
- 病假：每年带薪 12 天，病假工资 = 日工资 × 工龄系数（60%/70%/80%/90%）；事假每年上限 10 天（第十三条、第十五条）。
- 折现：日工资 = 月基本工资 ÷ 21.75；未休年假补偿 = 日工资 × 天数 × 300%（其中额外 200%）（第九条）。
- 舍入：各分项按未舍入日工资计算后四舍五入到分，分项之和与总额可能差 0.01 元，返回结果带 `rounding_note` 声明。

## 6. 自检（离线，无需 Key）

```bash
cd hr_assistant
python -m retrieval.selfcheck   # 14/14  条款切分与 BM25 检索 Top-1
python -m tools.selfcheck       # 39/39  身份、权限、口径、审计
python -m agent_selfcheck       # 47/47  Agent Loop、事件流、错误回滚、过渡文本撤回
python -m server_selfcheck      # 55/55  真实 uvicorn + 假 SSE 模型的端到端（SSE/越权/会话/审计）
python -m livecheck             # 真实 DeepSeek 三问冒烟（需 .env 中有效 Key）
```

## 7. 已知局限与生产化待办

1. **认证是演示级**：选工号进入不等于认证，生产必须接 SSO/企业身份；会话存内存，重启即失效。
2. **政策与数据是虚构示例**，阈值（5/7/10/15 天、60%–90%、300% 等）由示例拟定，替换真实制度后需同步 `tools/impl.py` 中的常量（病假 12 天、事假 10 天）。
3. **检索是 BM25 关键词检索**：同义改写召回有限；升级向量检索只需替换 `PolicyRetriever` 接口。
4. **未做多会话持久化与并发压测**：同一会话并发提问返回 409 busy。
5. **只接 DeepSeek 兼容接口**：`reasoning_delta` 已兼容，但 `deepseek-reasoner` 是否支持工具调用需按当时线上实测为准。
