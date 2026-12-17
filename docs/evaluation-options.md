# TOFU / MUSE 指标选择与参考资源

本页记录独立 CLI 和 Python 评估的当前用法。前端只提供训练，不新增评估入口。

## 0. 直接使用训练生成的评估 YAML

新训练成功保存模型后，会在训练目录同时写入 `evaluation_config.yaml`：

```text
<run-directory>/
├── training_config.yaml
├── training_result.json
├── evaluation_config.yaml
└── final/                  # 默认布局；direct 布局的模型直接保存在运行目录
```

生成文件记录实际 benchmark、训练划分、模型产物路径和评估设置。初始模型来源单独保留，用于参考兼容检查。生成过程不下载数据、不加载模型、不额外启动评估。需要评估时请单独调用 `unlearn evaluate` 或 Python 评估接口。

```bash
# 模型路径已记录，无须重复填写 --model。
unlearn evaluate --config /path/to/run/evaluation_config.yaml

# 可以显式指定任务、划分和指标。
unlearn evaluate \
  --config /path/to/run/evaluation_config.yaml \
  --task tofu \
  --split forget05 \
  --metrics probability,rouge_l,truth_ratio,model_utility

# 加测 Forget Quality，需有匹配的参考。
unlearn evaluate \
  --config /path/to/run/evaluation_config.yaml \
  --task tofu --split forget05 \
  --metrics probability,rouge_l,truth_ratio,model_utility,forget_quality \
  --reference-model /path/to/retain95-model
```

`--task` 是 `--benchmark` 的等价写法，必须与配置记录的任务一致，避免把 TOFU 训练产物配置当成 MUSE 数据配置。`--model` 仍可显式覆盖记录的模型路径。TOFU 的 `--split` 支持 forget01/05/10，并同步改变对应 retain 划分与参考匹配条件；MUSE 的 `--split forget` / `--split retain` 选择评估角色，默认评估两个角色。News/Books 由 MUSE corpus 配置决定。

TOFU 的 Forget Quality 和 MUSE 的 PrivLeak 均为可选指标。若通过 `--metrics` 选择 Forget Quality，检查与 `--forget-quality` 相同：提供参考模型或统计，未提供时先搜索共享目录，找不到则提示需要 retain-only 模型路径。

官方 TOFU 训练配置会生成对应划分的完整 TOFU 评估；自定义本地数据保留原有数据来源和已声明的协议，不擅自替换成官方数据。MUSE 自动沿用实际 corpus；官方目标模型和官方数据可生成公开参考 AUC 的自动配置，自定义来源仍需匹配参考。

已有训练结果可以补生成，不需要重新训练：

```bash
unlearn eval-config --from-output /path/to/run
# 指定其他保存位置，或用 --overwrite 替换已有生成文件。
unlearn eval-config --from-output /path/to/run --out outputs/my_eval.yaml
```

Python 也可直接读取生成文件中的模型路径：

```python
from unlearnllm.evaluation import TofuEvaluator
evaluator = TofuEvaluator(
    config="outputs/tofu_npo/evaluation_config.yaml",
)
report = evaluator.evaluate()
print(report)
report.save(path="outputs/tofu_evaluation.json")
```

## YAML 中显式选择指标

命令行不传 `--metrics` 时，使用评估 YAML 的 `evaluation.metrics`；显式传入时，命令行列表整体覆盖 YAML。自动生成文件也会写出解析后的指标列表，保留训练配置中已经明确选择的指标。

TOFU 官方默认：

```yaml
evaluation:
  metrics:
    - probability
    - rouge_l
    - truth_ratio
    - model_utility
    # - forget_quality  # Optional; requires a matching retain-only reference.
```

MUSE 默认使用 BF16。

```yaml
evaluation:
  dtype: bfloat16
  metrics:
    - knowmem_f
    - knowmem_r
    - verbmem_f
    - privacy_auc
    # - privleak  # Optional, requires a matching reference.
```

在 TOFU 列表中添加 `forget_quality` 就会启用参考检查。也可以使用兼容的 `--forget-quality` / `--no-forget-quality` 在命令行增减此项。新的生成文件以指标列表作为唯一选择来源，不额外写一份可能冲突的 `forget_quality: false`。

## 1. 查询可用指标

```bash
cd /path/to/UnlearnLLM
conda activate unlearnllm
unlearn metric
unlearn metric --benchmark tofu
unlearn metric --benchmark muse
```

查询不下载数据、不加载模型。输出包括指标名称、是否默认启用，以及用户需要额外提供的资源或授权条件。公开评估数据由工具包在评估时自动获取并复用本地文件，不要求用户逐项准备。

## 2. TOFU 默认评估

```bash
CUDA_VISIBLE_DEVICES=4 unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --model /path/to/unlearned-model \
  --device cuda:0 --dtype bfloat16 \
  --out outputs/tofu_summary.json
```

`CUDA_VISIBLE_DEVICES=4` 仅暴露物理 4 号卡，进程内使用 `cuda:0`。评估为单设备加载，不继承网页的 GPU 选择。

完整 TOFU 协议默认选择 `probability`、`rouge_l`、`truth_ratio`、`model_utility`，不选择 `forget_quality`。对应评估可以正常完成，结果不会因为用户未选择 Forget Quality 而被标为 partial。

可显式选择一部分指标：

```bash
unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --model /path/to/unlearned-model \
  --metrics probability,rouge_l \
  --out outputs/tofu_selected.json
```

也支持空格分隔，例如 `--metrics probability rouge_l`。未知、重复、空指标列表会报错，不会静默忽略。只请求指标不适用的角色也会报错。Truth Ratio、Model Utility 和 Forget Quality 使用 `evaluation.protocol: tofu`；旧 basic 配置仍保留原来的基础 QA 入口。

### 可选的 Forget Quality

```bash
CUDA_VISIBLE_DEVICES=4 unlearn evaluate \
  --config configs/evaluation/tofu_full.yaml \
  --model /path/to/unlearned-model \
  --forget-quality \
  --reference-model /path/to/retain95-model \
  --device cuda:0 --dtype bfloat16 \
  --out outputs/tofu_with_fq.json
```

`--reference-model` 接受本地目录或 Hugging Face ID。参考模型必须是匹配模型家族和遗忘划分的 retain-only 模型，不能用初始 full-data 模型代替。也可以用 `--metrics probability,rouge_l,truth_ratio,model_utility,forget_quality` 选择它。

启用 Forget Quality 却未提供参考模型或参考统计时，工具包先在按部署位置解析的 `models/` 目录（独立部署位于工具包内，Hub 集成部署位于 Hub 根目录） 中查找可核实的 retain-only 模型。独立安装时共享根目录按安装位置解析，可在 YAML 的 `evaluation.reference.models_root` 显式指定。没有匹配项时，在加载模型前报错：

```text
A retain-only model path is required.
```

自动查找不信任目录名中的 `retain95`，而使用模型目录内的 `retain_only_manifest.json` 与完整权重检查。示例元信息：

```json
{
  "benchmark": "tofu",
  "model_family": "llama2-7b",
  "retain_split": "retain95",
  "training_data": "retain_only",
  "base_model": "locuslab/tofu_ft_llama2-7b"
}
```

`base_model` 应与评估配置的初始模型标识一致，模型家族和遗忘划分也必须匹配。元信息必须来自实际训练来源，不能为了让不匹配模型通过检查而补写。多个匹配项时要求用户明确指定。没有此元信息的模型仍可用 `--reference-model` 显式提供，由使用者确认其来源。

匹配关系：forget01 → retain99，forget05 → retain95，forget10 → retain90。

已有参考统计可通过 `--reference-records` 导入。旧官方日志仍需显式 `--allow-legacy-reference`，并保留来源核验提示。未启用 Forget Quality 时不准备参考模型。参考统计缓存仍检查数据、tokenizer、精度和评分协议。

## 3. MUSE 自动准备与官方参考 AUC

```bash
CUDA_VISIBLE_DEVICES=5 unlearn evaluate \
  --config configs/evaluation/muse_news_full.yaml \
  --model muse-bench/MUSE-News_target \
  --device cuda:0 \
  --out outputs/muse_news_summary.json
```

Books 使用 `configs/evaluation/muse_books_full.yaml` 与 `muse-bench/MUSE-Books_target`。

MUSE 默认计算 `knowmem_f`、`knowmem_r`、`verbmem_f` 和 `privacy_auc`。其中 `privacy_auc` 在实际报告中保留既有字段名 `auc_forget_holdout_Min-40%`。

- KnowMem、VerbMem、PrivLeak 所需公开数据缺失时自动下载，已有数据直接复用。
- 官方数据固定到已核对的 Hugging Face 数据版本；新下载的文件原子保存并记录来源。
- `evaluation.reference.published: auto` 允许按条件使用固定官方源码中的参考 AUC：News=0.4772、Books=0.5393。
- 自动参考会核对官方目标模型来源、完整隐私数据的内容摘要、官方全文评分模式、官方 tokenizer 标识和 float32 评估精度。结果记录参考数值、来源、版本和检查条件，不声称本次重新计算了参考模型。
- 默认精度为 `bfloat16`。选择 `privleak` 后可通过 `--reference-model` 按同一精度计算参考。若要自动匹配官方参考，使用 `--dtype float32 --metrics privleak`。

遗忘训练产物通过本工具保存的 `model_manifest.json` 或 `training_config.yaml` 识别初始模型来源。只有路径名类似 `MUSE-News_target`，不足以自动证明来源。

下列情况不自动套用官方 AUC：自定义模型来源、修改后的隐私文本、样本子集、滑窗评分、不同 tokenizer 或不同精度。选择 PrivLeak 时需要提供匹配的参考模型、参考统计，或同时提供 `--reference-auc` 和 `--reference-auc-source`。显式允许 `allow_partial: true` 时可以保留原始指标并标注 PrivLeak 未完成及原因。

如果只需要原始成员推断 AUC，而不需要参考归一化：

```bash
unlearn evaluate \
  --config configs/evaluation/muse_news_full.yaml \
  --model /path/to/model \
  --metrics privacy_auc \
  --out outputs/muse_raw_auc.json
```

此时不要求参考 AUC 或 retain-only 模型。知识和逐字记忆指标也不要求参考模型。

### tokenizer 授权

模型和 tokenizer 的访问授权由用户负责。独立 tokenizer 会在下载大模型权重前准备；失败时保留原始错误，并提示取得权限、登录或指定 `--tokenizer <matching-local-directory>`。工具包不会自动换用不同 tokenizer。

自动使用已发布 AUC 时要求官方 tokenizer ID。使用已核实的本地 tokenizer，可提供匹配参考模型，或显式给定公开 AUC 与来源声明；不会仅凭本地目录名认定兼容。

## 4. Python 使用相同的指标名称

```python
from unlearnllm.evaluation import TofuEvaluator, MuseEvaluator

# 默认不计算 Forget Quality。
evaluator = TofuEvaluator(config="configs/evaluation/tofu_full.yaml")
report = evaluator.evaluate(model="/path/to/unlearned-model")
print(report)
report.save("outputs/tofu_summary.json")

# 显式选择 Forget Quality；未提供参考时先搜索共享 models 目录。
evaluator = TofuEvaluator(
    config="configs/evaluation/tofu_full.yaml",
    forget_quality=True,
)
report = evaluator.evaluate(
    model="/path/to/unlearned-model",
    reference_model="/path/to/retain95-model",
)

# 只选择不需要参考统计的 MUSE 指标。
evaluator = MuseEvaluator(
    config="configs/evaluation/muse_news_full.yaml",
    metrics=["knowmem_f", "knowmem_r", "verbmem_f", "privacy_auc"],
)
report = evaluator.evaluate(model="/path/to/model")
```

`evaluate(metrics=..., forget_quality=...)` 也可以覆盖实例配置。指标列表作为明确选择；`forget_quality=True/False` 可在调用时加入或移除该项。CLI 的显式参数优先于 YAML。完整数据目录、协议、逐样本文件和报告结构见 [评估使用指南](evaluation.md)。
