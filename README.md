# Echo-Agent · 电商售后智能体

Echo-Agent 用 LangGraph 编排客服和售后工具。DeepSeek 负责理解当前诉求、否定和订单指代。程序负责绑定客户和订单、核验知识依据、控制写入及恢复中断任务。所有订单、退款和支付回执均为模拟数据。

[核心评测报告](reports/agent-evaluation.json) · [模拟干预对照](reports/intervention-v4.json) · [独立实验](experiments/README.md) · [CI](.github/workflows/ci.yml)

## 快速启动

使用 Python 3.11，在仓库根目录执行。Windows 可直接运行 `start.cmd --offline --demo`。

```sh
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m harness --offline --demo
```

打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。进入「巡检与审批」，输入终端打印的后台口令。`--demo` 使用内存库并预置待跟进事项，退出后清空。演示完整退款流程时请去掉 `--demo`，使用未操作过的订单。

| 启动方式 | 行为 |
|---|---|
| `python -m harness` | 优先使用环境变量中的 `DEEPSEEK_API_KEY`，也可从当前项目 `.env` 读取该项。有密钥会发送脱敏问题和最近最多三轮对话，按量计费。无密钥时只提供快捷查询与人工登记 |
| `python -m harness --offline` | 显式本地模拟，可执行模拟退款和审批，不调用模型 |
| `python -m harness --offline --cli` | 终端对话，输入「退出」结束 |
| `python -m harness.mcp_orders 10088` | 通过 stdio 实际调用只读订单 MCP。去掉编号可独立启动 MCP 服务 |
| `docker compose up --build` | 容器默认离线模拟，端口仅映射到本机。SQLite 位于命名卷，`docker compose down` 停止服务并保留数据 |

容器可用 `docker compose run --rm --service-ports -e DEEPSEEK_API_KEY echo --live` 读取主机环境中的密钥。先停止占用同一端口的服务。镜像只复制应用和知识库，排除密钥、历史订单、实验数据及本地数据库。

## 两条工作流

### 用户咨询与退款

```text
客户 → 身份绑定 → 结构化理解 → 请求拆分 → 只读工具和 RAG
                                           ↓
                          资格与报价 → 明确确认或人工审批
                                           ↓
                             模拟支付回执 → 结果与轨迹
```

1. 输入「查订单 10088」，再问「物流到哪了，退货运费谁承担」。检查执行轨迹中的分项结果、工具参数和引用来源。订单 10091 属于 Bob，默认 Alice 无权读取。
2. 输入「申请退款 10090」，收到 199 元模拟报价后，在同一会话五分钟内单独发送「确认退款 10090」。在后台模拟失败、重试和到账。
3. 输入「申请退款 10089」进入大额审核。审批前可用「取消退款 10089」撤回。管理员可批准或拒绝并记录说明。「退款进度 10089」只查询本人记录。
4. 在回复下提交反馈。后台可查看未解决轮次、重复出现的知识缺口和历史工单建议。经验只影响已核实的资料排序和人工提示。

[语义协议](harness/model.py)只接收 v4 结构化结果，最多六个只读主题，不接受模型指定的身份、金额或执行参数。最近四轮保留脱敏历史与工具名，前后订单指代只从已核实历史中选择。会话闲置 30 分钟后失效。RAG 从 [知识库](knowledge/) 的 Markdown 小节检索，组合词法、概念向量和商品证据检查。可选本机 BGE 依赖见 [requirements-semantic.txt](requirements-semantic.txt) 和 [加载器](harness/embeddings.py)。

### 主动巡检与干预

[服务巡检](harness/operations.py)每 60 秒检查未接手工单、办结超时、失败退款及超过 72 小时无回执的退款。手动巡检调用同一流程。异常提醒按任务和阶段去重，不会自动批准或重新支付退款。

[业务调查](harness/decisions.py)比较最近一天与此前七天的退款、投诉和负面反馈，按商品或主题下钻。通过样本量与变化阈值才生成建议，比较执行成本与剩余损失。次日复盘记录后续样本，样本不足时不给出变化结论。前后对比不能证明因果。

[配送干预](harness/continuous.py)使用独立模拟表。工作台点击「持续运行」或「单步」，前五批建立基线。调查器在承运商、仓库、地区、商品、渠道及交叉分组间选择查询。每次调查最多五步，模型最多调用四轮，每次启动最多十二轮付费调查。默认本地运行，需显式勾选才启用付费调查。

- 比较观察、主动告知、催运、改派，展示成本、预计净收益和效果减半的压力情景。
- 执行时复核证据分组、预算、并行额度和动作目录。干预只作用于接下来的模拟批次，无法调用付款接口。
- 三批后对照同批订单的未干预结果，记录实际模拟净收益、误差和配对区间。已完成窗口供下一轮估计使用，连续无收益可触发冷却。暂停或重启后保留已提交批次，重启需手动继续。

## 可靠执行

| 控制点 | 机制 |
|---|---|
| 身份和权限 | 默认是仅供本机使用的 Alice 演示。配置 `HARNESS_ALICE_TOKEN` 或 `HARNESS_BOB_TOKEN` 后启用客户认证，客户端传 `X-Customer-Token`。管理员使用独立 `Authorization: Bearer …`。客户与管理员口令不得重复。MCP 绑定模拟 Alice，仅提供查询工具 |
| 工具边界 | [工具层](harness/business.py)校验工具名、参数集合和类型，核对订单绑定与归属。退款要求检查轨迹、整单实付、资格、报价期限及完整确认语句 |
| 事务和幂等 | SQLite `BEGIN IMMEDIATE` 与保存点使写节点和断点共同提交。每个订单至多一笔退款，回执事件按订单和版本唯一。重复审批或过期回执返回冲突 |
| 模型预算 | 默认每轮 10 个业务节点、16 次工具调用、32,768 tokens。由 `HARNESS_MAX_STEPS`、`HARNESS_MAX_TOOLS`、`HARNESS_TOKEN_BUDGET` 调整。发送前按 UTF-8 字节预留输入余量，限制输出，返回后按供应商用量结算。预留值是估计，无法精确计量 SDK 的内部重试 |
| 故障降级 | SDK 超时配置为 10 秒，临时错误最多重试一次。`HARNESS_BACKUP_MODEL` 可指定同接口备用模型，默认不启用。鉴权或余额错误跳过切换。故障时清除待确认报价，只允许查询和普通工单登记。恢复后需重新申请和确认 |
| 数据存储 | 默认 `.harness/service.sqlite`，`HARNESS_DB` 可修改位置。Redis 仅在配置 `REDIS_URL` 时缓存会话，异常时回读 SQLite。旧库启动时补充新表，不删除旧数据 |

[退款状态机](harness/aftersales.py)从 `processing` 开始。`settle` 进入终态 `settled`，`fail` 进入 `failed`，只有 `failed` 可用 `retry` 返回 `processing`。每次成功转换版本加一。超过 500 元的整单申请需人工审批，审批时重新读取订单。后台操作独立于模型，均为模拟业务。

### 请求重放与断点恢复

```sh
curl -X POST http://127.0.0.1:8765/api/chat -H "Content-Type: application/json" -d '{"session_id":"demo","request_id":"q001","question":"查订单10088"}'
```

[执行记录](harness/runtime.py)按客户、会话、请求编号隔离。`POST /api/chat` 和 `POST /api/stream` 都支持 `request_id`。客户端应在发送前生成编号，断线后原样重发。已完成请求复用原结果，未完成请求从已提交的最后一个节点继续。同一编号更换输入或模式会冲突。页面提供「恢复本次请求」，刷新页面后需自行保留原请求信息。未传编号时服务端自动生成，丢失响应后客户端无法据此去重。

并行执行受会话锁与数据库执行权约束。进程异常退出时，旧执行权在最后一次更新 120 秒后可被接管。已有更新请求或断点超过 30 分钟时拒绝续跑。已完成请求和审计记录持续保留，应按部署环境安排数据保留策略。通过 `GET /api/turns/{id}?session_id=…` 查看本人轨迹，通过后台 `GET /api/operations/interruptions` 查看最近中断节点和异常类型。更多接口见本地 [OpenAPI](http://127.0.0.1:8765/docs)。

## Agent Evaluation

```sh
python -m unittest discover -s tests -v
python -m harness.evaluation
python -m harness.stress
python -m experiments.benchmark
```

[评测脚本](harness/evaluation.py)默认使用隔离内存订单和离线模拟，输出 `.harness/evaluation.json`。`--live` 显式启用付费模型跑任务集，故障注入仍为本地执行。仅用合成问题。以下是[已保存的离线回归](reports/agent-evaluation.json)，不表示线上模型准确率。

| 指标 | 口径 | 本次离线结果 |
|---|---|---|
| 任务完成 | 预期结果、必需事实且未降级 | 11 / 11 |
| 工具选择 | 每轮完整有序工具序列 | 11 / 11 |
| 工具参数 | 按调用位置比对工具和参数，多调漏调均扣分 | 25 / 25 |
| RAG Recall@3 | 前三条包含预期知识小节 | 10 / 10 |
| 非法操作拦截 | 非法工具、参数、访问、回执及退款尝试 | 7 / 7 |
| 重复执行 | 注入中断后重放出现多条支付事件或新轮次 | 0 / 3 |
| 故障恢复 | 路由、查单、退款节点中断后复用同一请求完成 | 3 / 3 |
| 模型成本 | 模型上报输入与输出用量乘配置单价 | 离线 0 次请求 |
| P95 延迟 | 任务集端到端服务时间，最近秩法 | 见报告 `p95_ms` |

工作台汇总已保存客服轮次的调用量、P95、故障与恢复。`HARNESS_INPUT_CNY_PER_M` 和 `HARNESS_OUTPUT_CNY_PER_M` 分别设置每百万输入和输出 tokens 的人民币单价。无价格或缺少用量时标记未计价，使用同一组价格估算，不含独立实验与模拟调查费用。

[CI](.github/workflows/ci.yml)在 Windows 和 Linux 检查依赖、回归、评测和压力样例，另设 Linux 镜像启动与评测任务。项目面向本地单实例演示，生产接入仍需要真实身份提供方、支付渠道对账和独立审计存储。
