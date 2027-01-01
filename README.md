# Echo-Agent

**电商客服 Agent 与模拟交易工作台** · Python 3.11+ · LangGraph · FastAPI · SQLite

Echo-Agent lets a model gather evidence and draft retail actions. The server checks eligibility and requires the customer to confirm each change.

用户可以在一轮对话里查订单、问政策、申请办理。模型按需调用工具，缺少证据时可以多轮补查。在线客服不设固定模型请求次数上限，保留每轮 Token、工具和步骤预算。交易由服务端重新试算，只有用户确认后才会写入本地模拟库。

当前工作台使用 τ² 中文零售数据和独立的 Olist 历史巡检数据。零售业务写入本机的 `.harness/retail.sqlite`。

[29 秒离线演示](docs/images/demo.mp4) · [执行流程与交易时序](docs/flows.md) · [评测方法](experiments/README.md) · [API 与实现](架构与实现.md)

![离线工作台展示模拟订单查询、取消回执及 Olist 历史异常](docs/images/workbench.png)

*截图来自内存沙盘。左侧是 τ² 中文零售模拟交易，右侧是 Olist 历史回放。两套数据独立，演示不调用模型。*

## 本地运行

在仓库根目录运行。首次初始化需要联网下载锁定的数据，已有快照会复用。启动后访问 [本机工作台](http://127.0.0.1:8765)。

### macOS / Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m harness.setup
python -m harness --offline --demo --local-test
```

### Windows PowerShell

```powershell
python -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements.lock
.\.venv-win\Scripts\python.exe -m harness.setup
.\.venv-win\Scripts\python.exe -m harness --offline --demo --local-test
```

**快速体验**　选择模拟客户，点「开始测试」，查询一个待处理订单。在「我的订单与办理」生成取消预览，先放弃一次，再确认并重新查单。点击「巡检与审批」可查看历史异常。[详细演示步骤](调试说明.md)

- 上述 `--demo` 模式退出即清空改动。macOS 双击 `启动调试.command` 或 Windows 双击 `start.cmd` 会准备依赖和数据，默认离线启动并持久化到 `.harness/retail.sqlite`。
- 只体验零售功能可用 `python -m harness.setup --retail-only`。缺少 Olist 时历史巡检会单列数据错误。已有原始文件可按[数据接入说明](experiments/数据接入.md)本地导入。
- `--local-test` 仅用于独占的本机环境，同机用户也能进入模拟后台。共享环境请移除此参数。普通启动在终端打印测试邮箱和临时后台口令，也可设置环境变量 `HARNESS_ADMIN_TOKEN`。

### 可选在线模型

离线模式支持查单、表单办理和规则巡检。体验模型规划、政策问答和补查时，将 [.env.example](.env.example) 复制为 `.env` 并填写自己的 `DEEPSEEK_API_KEY`，或直接设置同名环境变量。

```sh
python -m harness --live --demo --local-test
```

只有显式 `--live` 或进程环境 `HARNESS_LIVE=1` 会启用模型，`--offline` 优先。在线请求按量计费，会发送脱敏后的问题、会话上下文和获准证据。请使用模拟信息。后台模型调查默认关闭，有独立预算。

### Docker Compose

先在宿主机完成完整的 `python -m harness.setup`。容器只读挂载两份快照，用独立卷保存模拟交易。默认离线启动，访问地址同上。

```sh
docker compose up -d --build --wait
docker compose logs echo
docker compose exec -T echo python -m harness.evaluation
docker compose down
```

## 系统架构

```mermaid
flowchart LR
    U[网页或 CLI] --> S[身份与会话校验]
    S --> G[LangGraph 执行图]
    G --> M[模型规划与回答]
    M --> Q[限量工具查询]
    Q --> E[证据整理与校验]
    E --> M
    G --> P[交易试算与预览]
    U -->|用户确认| C[确认服务]
    P -->|待确认单| C
    C --> DB[(SQLite 模拟库)]
    G -->|断点和轨迹| DB
    DB --> R[独立巡检]
    O[(Olist 只读库)] --> R
    R --> A[告警与人工复盘]
```

| 核心问题 | 实现 |
|---|---|
| 如何避免一轮多任务遗漏？ | [规划器](harness/tasks.py)按对象分批调度工具，[Case State](harness/case_state.py)分开本轮事实、历史快照与证据缺口 |
| 七种业务如何保持一致？ | [业务注册表](harness/retail/registry.py)关联各自的请求模型、政策章节和试算处理器，按当前权限和订单状态生成[模型参数](harness/retail_requests.py)与[工作台表单](harness/retail/forms.py) |
| 确认期间订单发生变化怎么办？ | [交易服务](harness/retail_actions.py)检查归属、会话、期限、版本和预览，原子写入并保存唯一回执 |
| 请求中途断开怎么办？ | [运行时](harness/runtime.py)绑定请求编号和输入，持久化节点断点。相同请求完成后重放原结果 |
| 如何调查履约异常？ | [历史巡检](harness/olist_monitor.py)按签收周对比此前四周，独立的[调查代理](harness/patrol_agent.py)按预算只读取证 |

## 验证与边界

```sh
python -m unittest tests.test_retail -v
python -m unittest discover -s tests -v
python -m harness.evaluation
```

需要验证工作台表单时，在装有 Node.js 18 或更新版本的环境运行 `python -m tests.retail_ui`。它在模拟页面元素上执行工作台脚本，向内存测试库提交七种业务的请求，核对预览、放弃、确认和重放。运行工作台本身只需 Python 和浏览器。

- **模拟零售**　500 名客户、1,000 笔订单、591 个规格。支持取消、更换付款方式、修改收货地址或默认地址、修改商品规格、申请退货和换货。没有真实支付、物流、身份认证或邮件投递。
- **历史巡检**　Olist 共 99,441 笔历史订单，其中 96,470 笔具备签收回放所需日期。历史观察不能用于推断实际干预收益。
- **效果评测**　离线逐单核验不调用模型，也不计算官方 τ²-Bench 成绩。
- **交易结果**　模型正文可能出错。请核对独立的交易状态、确认回执和订单记录。单机 SQLite 测试未覆盖多实例生产负载。

## 许可

原创代码采用 [MIT](LICENSE)。[第三方声明](THIRD_PARTY_NOTICES.md)列出 τ²-Bench、Olist 和 CSDS 的来源与使用范围。仓库不包含原始数据快照、私有工作库和封存测试集。
