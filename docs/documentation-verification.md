# UnlearnLLM 使用文档核对记录

日期：2026-12-10。

## 本次内容

- 重写中文 README，并补充英文 README。
- 七种方法指南：GA、NPO、SimNPO、ME、DPO、IDK、RMU。
- TOFU 和 MUSE News/Books 的 benchmark 使用指南。
- 通用训练配置、保留损失与 forget/retain 强度调节。
- 七份方法训练 YAML、七个无参 Python 示例、三份 benchmark 训练 YAML及示例拒答数据。
- 原 README 保留为 [实现与历史说明](implementation-and-history.md)，当前入口以新文档为准。

## 核对依据

参数、默认值和公式对照 `loss_configs.py`、`losses.py`、`objectives.py`、`engine/signals.py`、`updates.py`、`public_config.py` 与配置解析器；benchmark 和评估设置对照当前注册配置、指标目录、评估配置导出及参考匹配实现。

特别核对了 NPO 的序列总 NLL、SimNPO 的平均 NLL、ME 的 `KL(U || p)`、DPO 的序列概率与缩放，以及 RMU 的指定层更新、最后所选 block 观测和固定 MSE。

## 已执行验证

| 检查 | 结果 |
| --- | --- |
| 新训练 YAML 经真实解析器和不检查数据的预检 | 10 份通过 |
| 方法/benchmark 指南中的完整 YAML 与实际文件一致 | 9 个完整代码块通过；Books 另提供独立配置文件 |
| CLI 示例参数语法 | 66 条通过 |
| Python 示例 | 使用真实构造器/配置解析器，替换训练和评估执行后检查；19 次训练入口、2 次评估入口通过，覆盖七种方法 |
| 保留权重覆盖与禁用变体 | 用真实配置解析检查最终损失权重、保留项及兼容规则 |
| 自动生成评估配置 | 默认 TOFU/MUSE 指标与 benchmark 匹配 |
| 本地文件链接与 Markdown 锚点 | 通过 |
| 现有 Python 回归 | 411 passed，6 skipped |

回归跳过项包括需要显式启用的真实 GPU 测试、缺少官方参考源码 checkout 的对照检查，以及独立环境中不存在的共享前端参考目录。

验证没有下载训练数据或加载大型模型，也没有执行新 YAML 的真实遗忘训练。方法调参值是教学对照点，不是实测最优超参数；文档不预填 benchmark 数值或声称完成所有官方模型的全量复现。


演示风格更新：当前训练示例采用 `with` 和普通 `show_log` 函数，不使用 try/finally 或 lambda。指标查询已置于 README 评估示例之前，`unlearn metric` 的 TOFU/MUSE 查询实际执行通过。文档示例重新验证通过。
