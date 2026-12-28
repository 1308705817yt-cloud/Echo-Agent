# 从用户提问到交易回执

[核心模块与 HTTP 接口](../架构与实现.md) · [回到首页](../README.md)

## 在线问答

下图展示客服服务的在线路径。模型规划后只看到经授权的查询结果，服务端保留订单归属和交易规则。

```mermaid
flowchart TD
    A[核验用户与会话] --> B{请求是否已完成}
    B -->|是| C[返回幂等结果]
    B -->|新请求或可恢复| D[新建或恢复执行状态]
    D --> E[模型规划任务与工具]
    E --> F[服务端检查范围和调用预算]
    F --> G[分批查询订单、商品与政策]
    G --> H[Case State 归集本轮事实、历史和缺口]
    H --> I{程序一致性检查}
    I -->|未通过| J[阻断并记录原因]
    I -->|通过| K{模型核对原话和证据}
    K -->|需要新证据且仍有额度，最多一轮| F
    K -->|答复或追问| L[返回正文与独立交易状态]
    K -->|申请办理| M[服务端试算并生成待确认提案]
    K -->|允许转人工| N[登记工单]
```

[执行图](../harness/engine.py)根据节点结果推进。[运行时](../harness/runtime.py)绑定用户、会话、请求 ID 和输入摘要，拒绝同编号不同输入。写节点与断点共用外层事务。新会话或过期授权需要重新核验。正常在线路径使用两次模型请求，补查后可追加一次。断线重试、巡检调查和离线模式分别计量。

## 交易确认

```mermaid
sequenceDiagram
    actor U as 用户
    participant A as 工作台
    participant S as 交易服务
    participant DB as SQLite
    U->>A: 选择办理操作
    A->>S: 请求预览
    S->>DB: 读取本人账户与订单版本
    S->>S: 校验规则，计算金额和变更
    S->>DB: 保存提案，替换同会话旧提案
    S-->>U: 返回预览，5 分钟内可确认
    U->>A: 明确确认或放弃
    A->>S: 提案 ID、会话与布尔决定
    S->>DB: 开始事务，核对归属及提案状态
    alt 重放已完成的确认
        S-->>A: 返回原回执
    else 过期、放弃或版本变化
        S-->>A: 不执行业务变更
    else 校验通过
        S->>S: 重新试算，比较版本和预览
        S->>DB: 原子更新业务、投影及唯一回执
        DB-->>S: 提交成功，失败则回滚
        S-->>A: 返回系统回执
    end
```

聊天结果中的 `transaction_status` 仅表示本轮聊天有没有生成交易提案。普通答复为 `not_submitted`，已生成待确认单为 `awaiting_confirmation`。即使回答标记为 `resolved` 也不能据此认定交易成功。实际结果以确认接口返回的回执和订单复查为准。已确认的交易也不会改写历史聊天记录。

| 要验证的机制 | 代码与回归入口 |
|---|---|
| 选择证据、允许补查 | [调度](../harness/tasks.py) · [回答](../harness/claims.py) · [证据状态](../harness/case_state.py) |
| 确认事务、并发重放和回滚 | [交易服务](../harness/retail_actions.py) · [零售测试](../tests/test_retail.py) |
| 断点恢复与预算 | [断点结构](../harness/checkpoint.py) · [运行时测试](../tests/test_runtime.py) |
| 独立的只读巡检 | [巡检代理](../harness/patrol_agent.py) · [历史监测](../harness/olist_monitor.py) |
