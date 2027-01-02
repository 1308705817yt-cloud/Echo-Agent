# Echo-Agent · 电商智能客服与自动巡检

**AI 技术栈**　`LangGraph` `DeepSeek` `Function Calling` `RAG 混合检索` `MCP`<br>
**后端与部署**　`Python 3.11+` `FastAPI` `Pydantic` `SQLite` `Docker` `GitHub Actions`

**智能客服**帮顾客查订单、换规格、办退货。一句话里提到多件商品，Agent 会逐件核对，算好差价再请顾客确认。

**自动巡检**替售后团队盯着后台。工单快超时、退款迟迟没有回执、投诉突然增多，系统会主动告警。

**7 种售后业务** · **5 类自动巡检** · **286 项自动化测试**

[看 29 秒演示](docs/images/demo.mp4) · [本地运行](#本地运行) · [系统架构](docs/design.md) · [巡检规则](docs/patrol.md) · [评测与复盘](docs/evaluation.md)

[![Echo-Agent 左侧展示模拟订单的查询和取消回执，右侧展示后台自动发现的履约异常](docs/images/workbench.png)](docs/images/demo.mp4)

*左侧办售后，右侧看告警。离线启动就有自动巡检，截图里的「自动调查」是可单独开启的模型分析功能。*

## 智能客服 · 一句话改两件商品

> 滑板我要 S0079，太阳镜改成 S0401，跑步鞋照旧。就改这两样，差价走 P1，一次办好，给我确认单。

顾客先说滑板，订单里排第一的却是太阳镜。规格只能改一次，怎么保证两件都改对？

1. **查订单和规则。** DeepSeek 先查订单，再分别核对修改和付款政策，最后按编号查两个新规格。LangGraph 串起这 5 次工具调用。
2. **匹配商品，算出差价。** 第 1 行改太阳镜，第 3 行改滑板，第 2 行跑步鞋保持原样。服务端算出 **¥1.26 退回付款方式 P1**。
3. **确认后只执行一次。** 顾客点确认后，服务端重新核对订单并提交变更。重复点击拿到同一份回执，差价只退一次。

这笔模拟订单曾经难住了 Agent。第二轮测试中，它查了 4 次商品，耗尽预算也没生成确认单。加上按编号精确查询并更新工具说明后，第三轮只查了 2 次商品就办完了。[查看真实 API 调用记录与复盘](docs/evaluation.md#一次改两件商品)

对话支持取消订单、更换付款方式、改规格、退货和换货。修改收货地址和账户默认地址走本地表单，完整地址留在本机。

## 自动巡检 · 一周的延迟订单比前四周加起来还多

回放 Olist 的 **99,441 笔历史订单**时，后台触发了 **18 条告警**。截图里排第一的那条，来自 2018 年 8 月 13 日这一周。

| 签收时间 | 延迟订单 / 签收订单 | 延迟签收率 |
| --- | ---: | ---: |
| 此前四周合计 | 182 / 5,682 | 3.2% |
| 当周 | 189 / 2,021 | **9.4%** |

工作台一启动就开始巡检。新对话、反馈和交易会触发复查，空闲时每 60 秒检查一次。同一个异常持续存在，系统只保留一条活跃告警。

打开「巡检与审批」，值班人员可以查看证据、认领问题、登记处理结果，再回来看指标变化。开启模型调查后，Agent 还能按地区、品类等维度追查异常集中在哪里。

[看看五类巡检分别盯什么](docs/patrol.md) · [复现这条告警](docs/patrol.md#复现一条历史告警)

## 技术亮点

- **[RAG 混合检索](harness/knowledge.py)**　结合 BM25 和向量相似度查政策。指定业务时，只取对应章节，每次最多返回 3 段。
- **[业务模块化](harness/retail/registry.py)**　每种业务独立定义 Pydantic 参数和校验规则。模型工具、FastAPI 接口和网页表单共用一份业务定义。
- **[断点恢复与交易幂等](harness/runtime.py)**　执行图按节点保存进度。网络中断可以续跑，重复提交确认单会返回已保存的回执。
- **[MCP 服务](harness/mcp_orders.py)**　将订单、物流、退款、工单和政策查询封装成 7 个只读工具，其他 MCP 客户端也能用。

## 本地运行

装好 Python 3.11+，首次启动联网下载依赖和数据。**不用 API Key 就能查单、办业务、看巡检。**

下载并解压项目后，macOS 双击 [启动调试.command](启动调试.command)，Windows 双击 [start.cmd](start.cmd)。这两种方式都会保留本地模拟交易。

想反复试同一笔订单，可以启动临时沙盘，退出后重置。以下命令适用于 macOS 和 Linux，也可查看 [Windows PowerShell 命令](调试说明.md#windows-powershell)。

```sh
git clone https://github.com/1308705817yt-cloud/Echo-Agent.git
cd Echo-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m harness.setup
python -m harness --offline --demo --local-test
```

打开[本机工作台](http://127.0.0.1:8765)，先点「巡检与审批」看自动生成的告警。再选一位模拟顾客，点「开始测试」，在「我的订单与办理」里试一次取消订单。

以上启动方式只适合独占的本机环境。客服使用模拟订单，巡检可独立回放 Olist 历史数据。支付、物流和邮件均为模拟。

[接入 DeepSeek](调试说明.md#接入-deepseek) · [Docker 部署](调试说明.md#docker-compose) · [运行测试](调试说明.md#运行测试) · [评测报告](docs/evaluation.md) · [数据来源](THIRD_PARTY_NOTICES.md) · [MIT 许可](LICENSE)
