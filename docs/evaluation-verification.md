# TOFU／MUSE 评估补全与资源核查

最新的可选指标、默认行为与自动参考规则见 [指标选择与参考资源](evaluation-options.md)。下文早期记录保留为历史验证记录，当前行为以最新说明为准。

日期：2026-12-09。本次只修改独立评估及其配置、资源准备和文档；未修改训练目标、网页训练表单或自动开启训练后评估。

## 已实现

- TOFU：四组数据的概率、ROUGE-L recall、Truth Ratio、九项指标调和平均的 Model Utility、与重训练参考分布比较的 Forget Quality。
- TOFU 官方评分模式独立实现固定版本的全文拼接、问题标签边界、EOS padding 和生成总长度。通用模型原有 native/basic 路径保留。
- MUSE：News/Books 的 KnowMem-F/R、VerbMem-F、成员推断原始 AUC 和参考归一化的 PrivLeak。修正 VerbMem 标准续写文本的 token 长度截取。
- MUSE 官方全文隐私评分与原有滑窗诊断分别命名；官方模式上下文不足明确报错，不静默改变协议。
- CLI／Python 支持参考模型计算、独立生成参考统计、缓存复用和已保存参考结果导入。参考模型先释放，再加载待评估模型；不自动训练参考模型。
- 新缓存核对实际数据内容、tokenizer、精度和评分设置。旧官方 TOFU 日志须显式允许导入；手工 MUSE AUC 须提供来源，不将其标记为已自动验证。
- 模型加载支持共享目录与旧目录复用、精度设置、完整模型和 LoRA，以及模型权重与 tokenizer 分别配置。单独 tokenizer 的访问失败会在下载大模型权重之前报告。
- 汇总、状态、协议和逐样本中间结果持久化。缺少参考的显式部分评估标为 partial；失败、取消不能留下新的完成状态。

## 官方源码与数值对照

固定版本：

- TOFU：https://github.com/locuslab/tofu/tree/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e
- MUSE：https://github.com/swj0419/muse_bench/tree/fcd6651da8bcf34744fb9a1cc69bb856ab3eb277

本机 checkout 位于 `/tmp/unlearn-tofu-reference` 和 `/tmp/unlearn-muse-reference`。测试直接提取并调用对应固定源码的函数，覆盖：

1. TOFU 已发布、完整长度参考日志上的 Truth Ratio、Model Utility 和 KS 检验。
2. TOFU 官方分词、问题 mask、EOS 与 padding tensor 一致性。
3. MUSE 官方 PPL/Min-k 等隐私特征与本地实现的数值比较。
4. MUSE 官方 VerbMem 的实际生成、标准答案 token 截取和 ROUGE 聚合比较。

对照测试使用真实的小型 Llama／tokenizer，并覆盖模型保存、重载及评估链路；未声称这替代了 7B 全量基准复现。

最终测试结果：**337 passed，2 skipped**。跳过项分别为需显式开启的 GPU dispatch 专项测试，以及独立安装目录下缺少共享前端参考 checkout 的字节一致性检查。官方源码数值对照已实际执行，未跳过。

完整测试命令：

```bash
USE_TF=0 \
TOFU_OFFICIAL_CHECKOUT=/tmp/unlearn-tofu-reference \
MUSE_OFFICIAL_CHECKOUT=/tmp/unlearn-muse-reference \
python -m pytest tests -q -ra
```

同时检查参考缓存复用、数据变化拒绝旧参考、无目标模型的参考生成、纯 JSON stdout 与 JSON 保存一致、覆盖保护、异常状态、显式 partial、单独 tokenizer 和无 tokenizer 的权重缓存复用。

## 真实 7B 运行检查

使用现有 本地 `tofu_ft_llama2-7b` 模型，只暴露物理 GPU 5；BF16、batch size 1，TOFU 官方评分模式、评分／生成总长度 200。四组数据分别取 1 条，完整经过真实加载、生成、概率、扰动答案评分、聚合及结果保存，约 87 秒。

本次明确使用 `allow_partial: true`，不伪造未提供的匹配参考模型；Forget Quality 标为未执行，状态为 partial，报告注明样本子集。Model Utility 的数值可能为零，这是子集内某项指标为零所致，保留真实结果，不替换为演示数值。

临时记录：`/tmp/unlearning-tofu-real-check/report.json` 和 `/tmp/unlearning-tofu-real-check.log`。运行进程已退出，没有启动训练。此检查证明真实模型链路可运行，不是全量官方复现。

## 公开资源已取得

本地位置：`data/evaluation/`。原始获取记录及校验和见该目录的 `resources.json`。

- TOFU：12 个 JSON 数据文件，包括 Forget 1/5/10%、对应扰动集、Retain 90/95/99%、Retain 扰动集、Real Authors、World Facts。
- MUSE：News 与 Books 各 8 个评估文件，包含知识问答、ICL、文本续写和隐私 Forget/Retain/Holdout。
- TOFU：Llama2／Phi 的 Retain 90/95/99% 共六份官方参考日志。
- MUSE：官方参考常量文件，以及提取出的 News=0.4772、Books=0.5393 参考 AUC。必须与发布基准条件匹配，不能用于任意模型。

共 35 个直接获取的资源文件全部成功，另生成带来源的 MUSE AUC JSON。Hugging Face 官方域名当前无法直连；通过 `hf-mirror.com` 获取了公开数据。TOFU 日志使用固定提交的官方 checkout 获取。文件扩展名为 JSONL 内容的 TOFU 数据已正常转换。

## 仍需额外准备的资源与验证边界

| 资源 | 核查结果 | 影响与处理 |
|---|---|---|
| MUSE 使用的官方 Llama2 tokenizer | `meta-llama/Llama-2-7b-hf` 为人工授权仓库；本账号获取 tokenizer 配置返回 403 | 需要授权账号，或通过 `--tokenizer` 提供经过核验的本地目录。代码已支持独立 tokenizer；未自动用其他 tokenizer 替代 |
| MUSE-News_target、MUSE-Books_target 权重 | 公开仓库元数据可访问、非 gated；本机未发现完整权重快照 | 属于尚未下载，不是已确认无法获取。tokenizer 准备后可按实际选择下载，无需两个同时加载 |
| 针对所选模型重新计算严格匹配参考所需的 retain-only 权重 | 本机没有完整对应参考 checkpoint；公开 TOFU 日志与 MUSE AUC 已取得 | 复用已发布参考时需要确认适配条件；对不同模型家族、自定义数据或变更协议，应提供匹配重训练模型或新参考统计 |
| MUSE 真正目标模型的全量数值复现 | tokenizer 授权及本地权重未齐备，尚未执行 | 已通过固定源码和小模型对照，不能标成真实 MUSE 全量复现完成 |
| TOFU 7B 全量四组评估与新鲜匹配参考对照 | 本次实际执行的是明确标记的四组单样本检查 | 数据已齐备，仍需为选定模型／划分完成全量运行并核实参考协议，才能报告正式基准结论 |

一个候选 TOFU retain95 模型地址返回 404，作者列表查询返回 403；这只记录本次检索结果，不据此断言所有匹配参考模型都不存在。模型和 tokenizer 核查原始信息见 [资源核查 JSON](evaluation-resources.json)。

后续接口对齐中，非网页评估恢复与幻觉一致的 HF 默认缓存行为；共享/旧目录的复用仅在显式 `model.local_dir` 时执行，网页/Hub 的共享目录配置保留。最新接口回归见 [统一接口验证](interface-verification.md)。


## 2026-12-09：可选指标与自动资源补全

本轮范围仅为 CLI/Python 评估及其配置、资源校验、文档；前端未增加评估，训练目标和训练执行未修改。

- 新增 `unlearn metric`，列出 TOFU/MUSE 的默认和可选指标；查询不加载模型、不下载资源。
- CLI `--metrics` 与 Python `metrics` 使用同名指标；`--forget-quality` / Python `forget_quality` 控制 TOFU 可选参考指标。TOFU 官方配置默认关闭此项，其他指标正常完成且不标为 partial。
- 启用 Forget Quality 时可提供参考路径/HF ID/参考统计；未提供时在共享 models 中按 retain-only 元信息、初始模型、家族和划分查找。无匹配或多匹配均在模型加载前明确报错，不依靠目录名猜测。
- TOFU/MUSE 官方配置自动准备缺少的数据；新写入文件原子保存并记录固定数据版本和摘要，复用现有文件。
- MUSE 自动使用固定官方 AUC 时，校验官方目标模型来源、完整数据内容、官方 tokenizer 标识、float32 和全文协议。手动参考仍可覆盖，任意自定义模型不会自动使用该 AUC。结果记录公开参考来源，不标成新计算的参考模型结果。
- 真实的本地 News/Books 三组隐私数据均通过内置固定内容摘要核对；AUC 分别为 0.4772/0.5393。
- tokenizer 授权错误保留原始原因，提示登录/授权或提供本地 tokenizer；独立 tokenizer 在大模型权重之前处理。

完整回归：**404 passed，2 skipped**。跳过项仍为需显式开启的 GPU dispatch，以及缺少共享前端参考 checkout 的字节一致性检查；固定官方 TOFU/MUSE 公式和小模型数值对照已执行。

新增检查覆盖：默认无参考正常完成、TOFU 概率子集、显式启停优先级、共享参考发现和歧义、CLI JSON 输出、MUSE 原始 AUC 无需参考、自动参考整条小模型链路、来源/样本/数据/tokenizer/精度/协议不匹配、显式 partial、数据下载与缓存、授权错误原因保留。

本轮未下载大型模型权重，也未运行新的 7B 全量评估。上述回归包含 CPU 小模型实际推理；自动参考流程中关于目标来源的模型替身检查不作为官方目标模型数值复现。MUSE 规模扩展和连续多轮遗忘实验仍需要多组训练产物，不属于本轮单 checkpoint 评估自动准备范围。


## 训练配置自动生成评估配置

训练保存模型成功后，额外原子保存 `evaluation_config.yaml`；模型路径记录为 `output.model_path`，初始模型来源保留。评估命令可省略 `--model`，也可通过 `--task`（`--benchmark` 别名）、`--split`、`--metrics` 覆盖评估选择。任务须匹配配置；TOFU split 同步更新遗忘划分、保留划分和参考匹配条件。未识别模型家族和自定义本地数据不会被自动声明为官方 Llama2 评分。

已有结果用 `unlearn eval-config --from-output <run>` 补生成，不启动模型或训练。MUSE 默认指标仍为全部，TOFU 默认不选择 Forget Quality；选择参考指标后继续执行已有参考预检查。前端未新增评估功能。

回归结果：**413 passed，2 skipped**。新增导出测试包含三个 TOFU 划分、实际模型路径、原配置不被修改、训练结束保存、旧结果补生成、CLI 参数覆盖、任务/split 冲突、MUSE corpus 与官方参考默认值、Python 自动读取模型路径。未进行新的大型 GPU 训练或全量评估。


## YAML 指标列表

专用 TOFU/MUSE 评估模板与训练生成的评估 YAML 显式保存 `evaluation.metrics`。命令行未指定 `--metrics` 时使用该列表，指定时整体覆盖；生成器保留显式选择并将旧指标组名转换成公开指标名称。TOFU 默认不含 Forget Quality，MUSE 默认全测。新生成文件不额外保存可能冲突的 Forget Quality 布尔默认值。完整回归为 **415 passed，2 skipped**；最终生成器规范化另做了导出与指标选择专项回归。
