# Echo-Agent 独立实验

在仓库根目录运行。主服务、MCP、容器部署和基础评测都不需要导入本目录。除显式数据导入和可选在线实验外，以下命令均使用本地文件或隔离内存库。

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

[验证报告](../reports/csds-validation.json)只使用提问方文本。9,101 段训练对话拟合中文二字组 TF-IDF 主题中心。800 段验证对话中，394 组问答能明确映射到系统主题，涉及 303 段对话。按会话去重后有 353 个主题目标。精简后的空记忆模拟路由召回 127 个（35.98%），较精简前的 133 个少 6 个。整段提问取前三候选的基线召回 248 个。两者可用上下文和候选数量不同，均未评估在线模型。

单轮拒识实验要求第一名为可映射的只读主题、相似度至少 0.18、领先第二名至少 0.04。10,374 轮中接受 105 轮，43 轮有对应的可映射证据标注，命中 40 轮。覆盖很窄，不能据此推断线上能力。该分类器只在本目录运行。

800 段独立测试对话封存。`final` 需要确认当前验证协议指纹，首次执行先排他落锁。开发、CI 和启动服务均不调用它。数据浏览接口由 [独立实验工厂](api.py) 提供，需要显式构造和独立口令。

## 检索与路由对照

```sh
python -m experiments.evaluate
python -m experiments.benchmark
python -m experiments.contrast
```

- `evaluate` 比较词法检索、混合检索、带证据核验的检索，报告遗漏和错误作答。`benchmark` 合并客服、改写、多轮、授权及商品范围回归。可用 `--bge` 加载本地 BGE。
- `contrast` 对照规则与模型，区分模型实际成功、系统直接处理和降级。可用 `--holdout` 指定自备 JSONL 题集。`--live --project-key` 将调用付费模型，仅使用可发往外部的模拟文本。
- 结果文件使用新路径，保留既有报告。开发中反复检查过的样例只用于回归。

## 模拟干预与效果复盘

```sh
python -m experiments.lab
python -m experiments.intervention --seed 42 --batches 120
python -m experiments.intervention --compare --seed 42 --batches 120 --output .harness/paired-v4.json
```

`lab` 在内存中构造退款和投诉异常，观察巡检建议、案例复用和次日复盘。`intervention` 对相同订单与随机冲击比较固定先验和按历史窗口校准的策略，检查两组的暴露样本一致。

[本次十个种子对照](../reports/intervention-v4.json)每组 120 批，9 组改善、1 组退步。平均净收益差为 1,130 模拟元，近似 95% 区间为 344.34 至 1,915.66 模拟元。干预成本、效果和未干预结果来自模拟器，不能用作实际收入预测。
