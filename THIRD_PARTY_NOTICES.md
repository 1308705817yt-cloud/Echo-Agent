# 第三方来源与使用范围

[MIT 许可证](LICENSE)适用于 Echo-Agent contributors 有权授权的原创项目代码。外部数据、第三方依赖和服务分别遵循各自的条款。演示截图和视频展示的是本地模拟环境，画面中的样本和统计数据保留原来源标识。

| 来源 | 本项目的用途与处理 | 上游信息 |
|---|---|---|
| [Sierra Research · τ²-Bench](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa) | 中文区域快照用于模拟账户、商品、订单和政策。为订单和规格生成本地别名。下载文件清单与校验值见[锁文件](experiments/tau_retail.lock.json) | [MIT](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/LICENSE)，Copyright (c) 2025 Sierra Research。导入器同时下载并校验原始 LICENSE |
| [Olist · Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | v2 原始 ZIP 在本机转换为 SQLite，按签收周进行只读汇总和异常检测。历史统计与图示来自该处理，未修改上游文件 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。涉及该数据的衍生材料沿用此许可，商业使用请另行核对授权 |
| [CSDS](https://github.com/xiaolinAndy/CSDS) | 仅供独立研究实验，公开仓库保留分析程序和汇总。主服务和 CI 不需要原始语料 | 使用前请查阅上游说明。仓库不分发原始对话和封存测试集 |
| [DeepSeek API](https://platform.deepseek.com/) | 可选在线推理服务，需要用户自己的凭据，按实际调用计费 | 使用时适用服务提供方条款。请勿输入真实客户数据 |

依赖版本见 [requirements.lock](requirements.lock)。可选语义模型依赖单列在 [requirements-semantic.txt](requirements-semantic.txt)，未捆绑模型权重。
