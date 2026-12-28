> 以下是归档实验说明。当前工作台使用 τ² 中文零售与 Olist，请先查看[主项目说明](../README.md)。原全量对照命令自动将归档夹具挂载到隔离的临时目录。

# 任务型 Agent 与知识库原文直答

[τ²-Bench、Olist 和自带数据接入说明](数据接入.md)

在项目根目录运行。第一条仅检查输入，第二条向 DeepSeek 发送模拟问题并按量计费。

    python -m experiments.full_context
    python -m experiments.full_context --live --limit 1

[评测入口](full_context.py)默认读取[历史回归题](../tests/fixtures/legacy/cases.txt)，也可用 --cases 指定 UTF-8 文件。每行为“唯一题号|原始问题|评分标准”，只发送问题，最后一列可省略。

- Agent 在独立内存库中运行任务规划流程，每题新建会话。
- 唯一的对照使用同一模型，一条用户消息包含简短任务指令、knowledge 下全部 Markdown 原文和用户问题。不附系统提示、检索结果、工具、订单、物流或客服历史。
- 只有依据公开知识即可回答的题适合比较正确率。需查订单的题单独查看。uses_business_data 仅记录 Agent 是否使用过业务数据或流程，题目分类应在实验前按必要依据确定。

运行结果写到 .harness/full-context-时间戳.jsonl，包含路径、查询、工具失败、候选来源、质检、用量和答复。先隐藏分组评分，再查看取证记录。样本和评分规则应在调用前固定，不用开发题推断泛化能力。

## Olist 历史履约

```sh
python -m experiments.olist import
python -m experiments.olist report --output .harness/olist-current.json
```

已有 [Kaggle Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 原版 ZIP 可向 `import` 传 `--zip`。按实际送达周和承诺周回放，区分迟到、低评分和缺失评分。[历史报告](../reports/olist-backtest.json)用于观察关联，不给真实订单执行干预。回放与客服模拟订单没有共同身份映射。

## CSDS 与 TF-IDF 基线

```sh
python -m experiments.csds import
python -m experiments.csds validate
```

使用 [CSDS 官方仓库](https://github.com/xiaolinAndy/CSDS)发布的原始划分。已有原文件可向 `import` 传 `--source` 目录。导入校验 SHA-256、会话数、会话编号与重复发言序列。测试集仅在导入时做完整性检查，开发回放库只含训练和验证集。请遵循数据源许可，勿提交原始文件或明细。

[验证报告](../reports/csds-validation.json)只使用提问方文本。9,101 段训练对话拟合中文二字组 TF-IDF 主题中心。800 段验证对话中，394 组问答能明确映射到系统主题，涉及 303 段对话。按会话去重后有 353 个主题目标。逐轮空历史的模拟路由召回 196 个（55.52%），48 段多主题会话中有 15 段全部召回。共输出 444 个映射主题。整段提问取前三候选的基线召回 248 个。两者可用上下文和候选数量不同，均未评估在线模型。

单轮拒识实验要求第一名为可映射的只读主题、相似度至少 0.18、领先第二名至少 0.04。10,374 轮中接受 105 轮，43 轮有对应的可映射证据标注，命中 40 轮。覆盖很窄，不能据此推断线上能力。该分类器只在本目录运行。

800 段独立测试对话封存。`final` 需要确认当前验证协议指纹，首次执行先排他落锁。开发、CI 和启动服务均不调用它。数据浏览接口由 [独立实验工厂](api.py) 提供，需要显式构造和独立口令。
