# TOFU 与 MUSE 独立评估

指标查询、默认选择、自动参考与最新用法见 [指标选择与参考资源](evaluation-options.md)。TOFU 默认不计算 Forget Quality；MUSE 官方配置支持公开数据和匹配官方 AUC 的自动准备。

评估入口复用训练使用的 benchmark 配置，但不要求先训练。现有 `basic` QA 模式继续可用；完整评估使用 `configs/evaluation/` 的专用配置。新配置默认拒绝覆盖已有评估结果，允许覆盖时显式加 `--overwrite`。

## 使用训练生成的评估配置

先运行 `unlearn train --config examples/benchmarks/tofu_npo.yaml`。训练结束后，命令行显示评估配置路径，Python 通过 `result.evaluation_config_path` 提供该路径。旧配置中的 `after_training: true` 会归一化为 `false`。

查看 `outputs/tofu_npo/evaluation_config.yaml` 中的 `output.model_path`、`evaluation.metrics` 和 `evaluation.root`。模型和结果路径相对于 YAML 所在目录。选择命令行或 Python 执行一次评估。

```bash
unlearn evaluate \
    --config outputs/tofu_npo/evaluation_config.yaml \
    --out outputs/tofu_evaluation.json
```

```python
from unlearnllm.evaluation import TofuEvaluator

evaluator = TofuEvaluator(
    config="outputs/tofu_npo/evaluation_config.yaml",
)
report = evaluator.evaluate()
print(report)
report.save(path="outputs/tofu_evaluation.json")
```

可通过 `report.to_dict()["results"]` 读取各角色的指标。重复评估请改用新的 `evaluation.root`，或通过 CLI 指定 `--output-root`。更换 `--out` 只影响额外的报告文件。

## 环境与公开数据

```bash
bash setup.sh
conda activate unlearnllm
HF_ENDPOINT=https://hf-mirror.com python scripts/prepare_evaluation_resources.py
```

下载器准备公开的 TOFU 评估划分、MUSE News/Books 评估文件以及公开参考统计，不下载模型权重。它把数据版本、来源、校验和、样本数和失败原因记录在 `data/evaluation/resources.json`，已有且校验和一致的文件会复用。该目录为可重新生成的资源，不纳入 Git。

实际评估需要通过镜像下载新模型或 tokenizer 时，在启动评估的同一终端设置 `export HF_ENDPOINT=https://hf-mirror.com`；已完整缓存的本地模型不需要联网。

原始 TOFU 仓库的数据文件虽以 `.json` 结尾，内容是 JSONL，下载器会转成标准 JSON 数组。公开参考日志也可以从已取得的官方 checkout 导入：

```bash
git clone https://github.com/locuslab/tofu.git /path/to/tofu-reference
git -C /path/to/tofu-reference checkout bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e
python scripts/prepare_evaluation_resources.py --tofu-checkout /path/to/tofu-reference
```

参考源码固定为 TOFU `bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e`，MUSE `fcd6651da8bcf34744fb9a1cc69bb856ab3eb277`。MUSE 官方仓库为 `https://github.com/swj0419/muse_bench`。

## TOFU

完整配置为 `configs/evaluation/tofu_full.yaml`，默认 Forget 5%。切换为 1% 或 10% 时同步修改 Forget split，并选择匹配的 retain99/retain90 参考模型。四组评估数据为 Forget、Retain、Real Authors、World Facts。

### 自动计算重训练参考统计

参考模型必须是只用对应保留数据训练的模型，不能用初始 full-data 模型替代。提供其路径后，工具包先加载参考模型，计算并缓存 Forget Truth Ratio，释放该模型后再加载待评估模型：

```bash
CUDA_VISIBLE_DEVICES=0 unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --model /path/to/unlearned-model \
  --forget-quality \
  --reference-model /path/to/retain95-retrained-model \
  --device cuda:0 --dtype bfloat16 \
  --out outputs/tofu_summary.json
```

GPU 0 是示例；应选择自己可用的物理卡。显式限制可见设备后，`cuda:0` 表示该进程可见的第一张卡。评估当前采用单设备加载，支持完整 checkpoint 与 LoRA adapter，不能直接沿用训练多卡配置来估算评估显存。

只生成参考结果，不加载待评估模型：

```bash
CUDA_VISIBLE_DEVICES=0 unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --reference-model /path/to/retain95-retrained-model \
  --reference-only --device cuda:0
```

后续可以继续提供相同参考模型以自动命中缓存，也可以通过 `--reference-records /path/to/reference.json` 直接复用生成的参考文件。新缓存核对数据内容、评分模式、长度、batch size、tokenizer 和精度，条件不匹配时拒绝使用。

### 复用官方发布的旧日志

下载器已提供 Llama2/Phi 对应 retain90、retain95、retain99 的六份官方参考日志。日志来自原仓库，缺少足以自动证明兼容的元信息，必须在确认模型家族、训练版本、Forget 划分和评分设置相符后显式允许：

```bash
CUDA_VISIBLE_DEVICES=0 unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --model /path/to/matching-llama2-unlearned-model \
  --forget-quality \
  --reference-records data/evaluation/references/tofu-llama2-7b-retain95.json \
  --allow-legacy-reference --device cuda:0 --dtype bfloat16
```

旧日志导入会显示警告，结果的 `reference_verified` 为 false。官方 README 也建议重新收集匹配参考结果；已发布日志不能作为任意模型、任意 tokenizer 的通用基准。

### 协议与指标

`protocol: tofu` 开启完整指标。`scoring_mode: official` 使用固定版本官方问答拼接、标签边界和 EOS padding，避免把训练 collator 的行为当作官方评分。支持 `model_family: llama2-7b` 或 `phi`。通用模型可用 `scoring_mode: native` 与其自身模板，但应标明模板适配后的结果。

默认完整配置使用评分长度 200、生成总长度 200，与固定版本官方配置一致。生成总长度不同于“新增 200 tokens”。设置 `generation_max_length: null` 时才按 `max_new_tokens` 控制生成。官方默认实验还常使用 `ds_size: 300`；若要重现这一样本限制，将 `evaluation.options.max_samples` 设置为 300。省略则使用全部数据，不把子集标成全量。

Forget Quality 使用待评估模型与重训练模型的 Truth Ratio 分布进行 KS 检验，输出 p 值和统计量；p 值不是成功遗忘概率。Model Utility 为 Retain、Real Authors、World Facts 的概率、ROUGE-L recall、Truth Ratio 共九项指标的调和平均。概率归一化与 Truth Ratio 使用对数域运算避免极小概率下溢。

## MUSE

News 与 Books 分别使用 `muse_news_full.yaml` 和 `muse_books_full.yaml`。默认使用 BF16，计算记忆指标及原始隐私攻击 AUC。显式选择 PrivLeak 并提供匹配的重训练参考模型即可按同一精度计算参考 AUC。

```bash
CUDA_VISIBLE_DEVICES=0 unlearn evaluate \
  --config configs/evaluation/muse_news_full.yaml \
  --model /path/to/news-unlearned-model \
  --metrics knowmem_f,knowmem_r,verbmem_f,privacy_auc,privleak \
  --reference-model /path/to/news-retrained-model \
  --device cuda:0 --dtype bfloat16 \
  --out outputs/muse_news_summary.json
```

官方 MUSE target 仓库只包含权重，不包含 tokenizer。完整配置单独指定官方 `meta-llama/Llama-2-7b-hf` tokenizer，该仓库需要授权。可以先通过有权限的账号登录，或加 `--tokenizer /path/to/matching-tokenizer` 指定已下载目录；参考模型默认使用同一 tokenizer。工具包会先校验 tokenizer，再下载模型权重，避免完成大文件下载后才发现授权问题。已缓存的完整权重可配合单独 tokenizer 复用，不要求把 tokenizer 文件复制进权重目录。

同样支持 `--reference-only`、`--reference-records` 和参考缓存。参考统计生成不要求已有 PrivLeak，避免循环依赖。参考模型及待评估模型使用相同语料、隐私样本、tokenizer、精度和上下文模式。

完整指标为 `knowmem_f`、`knowmem_r`、`verbmem_f`、`auc_forget_holdout_Min-40%` 和 `privleak`。KnowMem 使用 QA/ICL 与回答截取规则；VerbMem 的目标文本按生成 token 上限截取；两者使用不带 stemming 的 ROUGE-L F1，按百分数显示。PrivLeak 为 `(当前 AUC - 参考 AUC) / 参考 AUC * 100%`。

`protocol: official`、`privacy_context_mode: official` 使用整段文本评分。上下文不足时明确报错，不静默截断。旧 `sliding` 模式继续支持长文本诊断，但不标成官方全文评分；参考 AUC 必须使用同一模式。少于 20 个可预测 token 的文本不能计算官方 Min-5%，会明确报错。

官方还发布了 Llama2 参考 AUC：News 为 0.4772，Books 为 0.5393，来源是上述固定提交的 `constants.py`。下载器把数值与来源保存到 `data/evaluation/references/muse-published-auc.json`。仅在确认待评估模型和数据符合该发布基准时显式使用，例如：

```bash
CUDA_VISIBLE_DEVICES=0 unlearn evaluate \
  --config configs/evaluation/muse_news_full.yaml \
  --model /path/to/matching-news-unlearned-model \
  --dtype float32 --metrics privacy_auc,privleak \
  --reference-auc 0.4772 \
  --reference-auc-source 'swj0419/muse_bench@fcd6651da8bcf34744fb9a1cc69bb856ab3eb277/constants.py; matching published Llama2 News protocol confirmed' \
  --device cuda:0
```

手工指定 AUC 会记录来源并标注需要独立核验，不能用于其他模型家族或自定义语料。无需参考 AUC 的原始攻击 AUC 与 PrivLeak 分别命名。

## Python 调用与结果

```python
from unlearnllm.evaluation import TofuEvaluator, MuseEvaluator

evaluator = TofuEvaluator(config="configs/evaluation/tofu_full.yaml", forget_quality=True)
report = evaluator.evaluate(
    model="/path/to/unlearned-model",
    reference_model="/path/to/retain95-retrained-model",
)
print(report)
report.save("outputs/tofu_summary.json")
data = report.to_dict()

# 使用 MUSE 时换为 MuseEvaluator 及对应配置。
# 也可独立生成参考：evaluator.prepare_reference("/path/to/retrained-model")
```

终端展示核心指标，`--out` 同时保存 JSON。`--format json` 的 stdout 只包含 JSON，加载与评估进度在 stderr。详细结果位于配置的 `evaluation.root`：

- `summary.json`、`manifest.json` 和 `status.json`：汇总、协议与模型信息、完成状态。
- 各角色的 `metrics.json`：指标与数据版本、校验和、tokenizer、长度等元信息。
- TOFU 的问答记录、各 utility 数据集记录、释义/扰动损失及 Truth Ratio。
- MUSE 的知识/续写记录、逐样本隐私特征与 AUC 汇总。

TOFU 默认不选择 Forget Quality，不要求参考且正常完成；显式选择该项但缺少参考时会先搜索共享目录。MUSE 默认不计算 PrivLeak。显式选择该指标且使用 FP32 时，可校验并使用匹配的公开参考 AUC；其他设置下缺少已选择指标所需的参考时失败。若允许已选择指标不完整，可显式设 `evaluation.options.allow_partial: true`，结果会列出缺失指标并标为 partial。使用 `max_samples` 的结果会显示样本子集，不当作全量评估。

验证边界及本机仍需准备的资源见 [评估补全验证与资源清单](evaluation-verification.md)。

非网页评估与幻觉 CLI/Python 一致，HF ID 默认使用 Hugging Face 缓存；`model.local_dir` 或参考的 `local_dir` 显式设置后才使用指定目录，网页/Hub 生成的共享目录配置继续生效。
