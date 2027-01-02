# Echo-Agent · 电商智能客服与自动巡检

`LangGraph` `DeepSeek` `Function Calling` `RAG` `MCP` `Python` `FastAPI` `Pydantic` `SQLite` `Docker` `GitHub Actions`

**订单取消了，谁来盯着这笔退款？**

Echo-Agent 帮顾客查订单、改规格、办退换货。对话结束后，后台继续巡检，遇到退款没回执、工单快超时、投诉突然增多，就主动提醒售后团队。

**7 种售后业务** · **5 类自动巡检** · **286 项自动化测试**

[看 29 秒演示](docs/images/demo.mp4) · [本地运行](调试说明.md) · [系统设计](docs/design.md) · [评测与复盘](docs/evaluation.md)

[![Echo-Agent 工作台左侧展示订单取消与退款回执，右侧展示自动巡检发现的履约异常](docs/images/workbench.png)](docs/images/demo.mp4)

> 我下错单了，帮我取消这笔订单。钱退到哪张卡？多久能到账？

以信用卡支付的模拟订单 00001 为例。DeepSeek 通过 Function Calling 查订单和付款记录，再用 [RAG](harness/knowledge.py) 查退款政策。[LangGraph](harness/engine.py) 负责串起这些步骤。信息不够就继续查，需要顾客做决定时就停下来问。

确认单写明 **¥18,042.71 原路退回信用卡，预计 5 至 7 个工作日到账**。顾客点「确认执行」后，服务端重新核对订单，用一次 SQLite 事务写入变更和回执。即使网络卡顿连点两次，也只退一笔。

顾客关掉页面，[自动巡检](docs/patrol.md)继续跟进。交易、对话和反馈都会触发检查，服务空闲时每 60 秒查一次。超过 7 个工作日还没收到退款回执，系统就提醒值班人员对账。同一个问题持续多天，也只保留一条活跃告警。[查看退款巡检测试](tests/test_operations.py)

巡检也能发现整家店的配送异常。回放 Olist 的 **99,441 笔历史订单**时，系统触发了 18 条告警。截图里的第一条就很典型，**一周有 189 笔订单延迟签收，比此前四周加起来的 182 笔还多**，延迟率从 3.2% 升到 9.4%。[复现这条告警](docs/patrol.md#复现一条历史告警)

同一套工作台还能改付款方式、改商品规格、办退换货，以及修改订单收货地址和账户默认地址。七种业务各有一套 [Pydantic 校验规则](harness/retail/registry.py)，FastAPI 接口和网页表单共用这些定义。其他客户端也可以通过 [MCP](harness/mcp_orders.py) 调用 7 个只读工具。

**想自己试试？** 准备 Python 3.11+，首次联网下载依赖和数据。macOS 和 Linux 在终端运行以下命令，Windows 用 [PowerShell 启动](调试说明.md#windows-powershell)。

```sh
git clone https://github.com/1308705817yt-cloud/Echo-Agent.git
cd Echo-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m harness.setup
python -m harness --offline --demo --local-test
```

打开[本机工作台](http://127.0.0.1:8765)，先点「巡检与审批」看告警，再选一位模拟顾客，在「我的订单与办理」里试一次取消订单。**离线就能查单、办业务、看巡检。** 想体验自然语言对话和自主补查，可以[接入 DeepSeek](调试说明.md#接入-deepseek)。

上面的命令适合独占的本机环境，退出后重置沙盘。订单、支付和物流均为模拟，Olist 历史数据独立回放。

[Docker 部署](调试说明.md#docker-compose) · [运行测试](调试说明.md#运行测试) · [数据来源](THIRD_PARTY_NOTICES.md) · [MIT 许可](LICENSE)
