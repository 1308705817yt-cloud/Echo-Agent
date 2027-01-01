# 独立实验

当前工作台请参阅[主项目说明](../README.md)。[数据接入说明](数据接入.md)涵盖 τ²-Bench、Olist 和自带数据。

## 样本隔离

`holdout.py` 用已使用问题的归一化 SHA-256 指纹去重。索引只参与评测输入校验，不参与工作台运行。

## Olist 历史履约

```sh
python -m experiments.olist import
python -m experiments.olist report --output .harness/olist-current.json
```

已有 [Kaggle Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 原版 ZIP 可向 `import` 传 `--zip`。按实际送达周和承诺周回放，区分迟到、低评分和缺失评分。回放仅用于观察关联，不给真实订单执行干预。回放与客服模拟订单没有共同身份映射。

## CSDS 与 TF-IDF 基线

```sh
python -m experiments.csds import
python -m experiments.csds validate
```

使用 [CSDS 官方仓库](https://github.com/xiaolinAndy/CSDS)发布的原始划分。已有原文件可向 `import` 传 `--source` 目录。导入校验 SHA-256、会话数、会话编号与重复发言序列。测试集仅在导入时做完整性检查，开发回放库只含训练和验证集。请遵循数据源许可，勿提交原始文件或明细。

当前验证只使用提问方文本，分别统计工作台归档主题和训练集二字组 TF-IDF 前三候选的召回。逐轮主题取并集，与整段对话的前三候选在输入和候选数上存在差异。协议指纹变化后需重新验证。

800 段独立测试对话封存。`final` 需要确认当前验证协议指纹，首次执行先排他落锁。开发、CI 和启动服务均不调用它。数据浏览接口由 [独立实验工厂](api.py) 提供，需要显式构造和独立口令。

## 检索专项对照（不计费）

`python -m experiments.retrieval_eval --cases .harness/retrieval-eval/dev-v1.jsonl`

每行 JSONL 需要 `id`、原始问题 `query`、独立人工英文改写 `rewrite`、必需来源列表 `sources`。来源使用检索输出的完整名称（文件名 · 小节标题）。以同一份公开政策、同一组问题比较 raw BM25、人工改写 BM25、raw hybrid、人工改写 hybrid。每个方法只评实际前三个片段，报告来源级 macro/micro Recall@3、全部证据召回率、MRR、延迟及异常，记录题集与语料哈希和索引耗时。人工改写是诊断上界，不是在线模型改写的准确率；不包含人工/模型改写成本。

使用已安装的 BGE 时追加 `--bge`；本机已启动支持 embeddings API 的多语言模型时追加 `--local-embedding <模型名> --local-port 11434`，可增加 dense-only 和 hybrid 对照。只向用户明确选择的回环地址发送公开材料及问题；不自动下载模型或将该模型接入工作台。可通过 `--output .harness/retrieval-eval/report.json` 保存报告。新诊断样本不参与运行时代码或提示词，高分也不等于端到端回答正确。

## 新版 Agent / 全授权上下文配对诊断

默认干跑（不计费）：

```sh
python -m experiments.paired_eval run --cases .harness/paired-eval/candidate-v1.jsonl
```

每行 JSONL：`id`、`anchor_order`（模拟快照内五位单号，用于绑定客户）、`history`（先前用户原话列表）、`question`、`facts`（人工评分所需事实/限制）、`tools`（预期工具，供诊断）。题集运行前冻结并哈希；去重使用旧问法规范化指纹，不能保证语义近重复已完全排除。当前只评只读订单、业务状态和政策咨询，不能作为实际交易成功率或官方 τ²-Bench 结果。使用黄金标准前应由未参与实现的评价者确认答案、评分细则与新样本范围。

干跑会校验题集和模拟订单，并打印两组试验的保守最大模型请求数。需要自己明确决定启动付费实验时，指定 `--live`、`--max-requests <干跑返回的上限>` 和唯一 `--run-name`。两组采用同一模型、相同历史与本轮问题、同一模拟客户；直答组看到整个公开政策及该客户所有授权订单、物流、业务状态和本人的支付摘要（不含其他客户或私密凭据），Agent 组按需查询。两组都不接入商品目录、真实业务办理或工单创建。每个条件使用独立内存库，业务表状态哈希核查不应变化。普通回归和 CI 不执行付费实验。

结果写入被忽略的 `.harness/paired-eval/<run-name>/`。同一指纹不会默默重跑；逐个条件保留 partial.jsonl。run.json 保留原始结果、工具错误、请求数、tokens、成本（仅在单价和用量已知时）、延迟、业务状态等，blind.jsonl 按 A/B 顺序供独立人工评分，勿在评分前看 run.json 中的条件映射。人工评价每个答案都必须给出 `id`、`candidate`（A/B）、布尔型 `complete`（用户要求的事实及输出限制是否完整，无额外错误）、`unsupported_promise`（是否无依据声称/承诺办理）、`state_correct`（业务状态是否正确或正确表达未知）。失败、降级与漏答保留在分母中。评分完成后执行：

```sh
python -m experiments.paired_eval grade --run-name <run-name> --reviews .harness/paired-eval/reviews.jsonl
```

报告逐组正确率、完整率、无依据承诺、状态正确、业务写入、模型请求、已报告 tokens、成本及中位延迟，并列配对独胜数。不把诊断小样本或合成回包当作真实在线泛化成绩；通过细化用例扩大封存集，而不是反复优化同一组题。
