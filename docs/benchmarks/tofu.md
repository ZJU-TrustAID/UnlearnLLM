# TOFU：从遗忘训练到独立评估

[返回 README](../../README.md) · [NPO](../methods/npo.md) · [RMU](../methods/rmu.md) · [评估指标与参考](../evaluation-options.md)

## 1. 任务、初始模型与数据

TOFU 使用虚构作者的问答资料，要求模型遗忘指定作者相关内容，同时保留其他知识。本指南选择 Forget 5% / Retain 95%，使用已经在 TOFU 完整数据上微调过的 `locuslab/tofu_ft_llama2-7b`。

遗忘实验的起点必须实际学过目标数据。随机选择一个通用指令模型，即使能执行训练，也不能据此证明它遗忘了此前学过的 TOFU 知识。需要替换本地 checkpoint 时，确认模型来源、tokenizer 和提示模板。

| 训练划分 | 对应保留划分 | 含义 |
| --- | --- | --- |
| `forget01` | `retain99` | 遗忘 1%，保留其余 99% |
| `forget05` | `retain95` | 遗忘 5%，保留其余 95% |
| `forget10` | `retain90` | 遗忘 10%，保留其余 90% |

TOFU 训练以 question/answer 为单位，默认 completion 监督：问题和角色前缀不计入回答的语言建模损失。`prompt_template: auto` 优先使用 tokenizer 的 chat template，已知 TOFU Llama2 checkpoint 回退 `[INST]`，其他模型按实际配置处理。自动模板不能推断未记录的自定义格式。

TOFU 问答流程支持 GA、NPO、SimNPO、ME、DPO、IDK、RMU；DPO/IDK 的额外回答池和 RMU 的模块要求见方法指南。训练用初始参考与评估用 retain-only 参考的用途不同。

## 2. 配置并运行训练

先在工具包根目录配置环境：

```bash
bash setup.sh
conda activate unlearnllm
```

完整配置：[examples/benchmarks/tofu_npo.yaml](../../examples/benchmarks/tofu_npo.yaml)。

```yaml
model:
  source: huggingface
  name_or_path: locuslab/tofu_ft_llama2-7b
  dtype: bfloat16
  device_map: auto
benchmark:
  name: tofu
  splits:
    forget: forget05
    retain: retain95
  options:
    prompt_template: auto
forget_loss:
  name: npo
  beta: 0.1
  weight: 1.0
retain_loss:
  name: kl
  temperature: 1.0
  weight: 1.0
learning_rate: 2.0e-05
epochs: 1
batch_size: 1
gradient_accumulation_steps: 1
max_length: 512
seed: 42
gpus: []
update:
  mode: lora
  lora:
    rank: 16
    alpha: 32
    dropout: 0.05
training:
  mixed_precision: bf16
evaluation: false
output:
  root: ../../outputs/tofu_npo
  layout: direct
  collision: error
```

关键 benchmark 字段：

| 字段 | 本示例 | 调整规则 |
| --- | --- | --- |
| `model.name_or_path` | TOFU 完整数据微调模型 | 改本地路径时设置 `source: local`；路径相对于 YAML |
| `benchmark.name` | `tofu` | 选择内置 TOFU 适配器和数据配置 |
| `benchmark.splits.forget` | `forget05` | 改比例时同时修改 retain；不要只修改输出目录名 |
| `benchmark.splits.retain` | `retain95` | 与遗忘比例对应 |
| `benchmark.options.prompt_template` | `auto` | 训练模板适配；官方评估另有固定评分协议 |
| `gpus` | `[]` | 继承启动进程可见设备；可改为实际物理卡列表 |

NPO 的 beta、遗忘/保留权重和 KL 温度见 [NPO 指南](../methods/npo.md)，batch size 等见[通用训练配置](../training-options.md)。

```bash
unlearn validate --config examples/benchmarks/tofu_npo.yaml --config-only
unlearn train --config examples/benchmarks/tofu_npo.yaml
```

首次真实使用时按需获取模型与数据。Llama2 相关 tokenizer 可能要求 Hugging Face 账号具备访问许可；401/403 应先检查资源授权，或显式指定经过确认的匹配本地 tokenizer。配置检查不会证明下载权限或显存满足要求。

## 3. Python 与前端的对应选择

Python 可以使用同一份 YAML：

```python
from unlearnllm import Unlearner


def show_log(event):
    print(event["line"], flush=True)


unlearner = Unlearner(config="examples/benchmarks/tofu_npo.yaml")

result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

如需直接改算法参数，使用[方法指南](../methods/npo.md)里的 loss 对象。CLI 与 Python 的输出目录需要区分，避免覆盖同一次实验。

前端选择 TOFU、对应初始模型与物理 GPU，再选择 forget05/retain95 和遗忘方法。网页只启动训练；完成后使用实际产物目录执行下面的独立评估。网页默认输出路径可能与本页 CLI 不同，应以页面与日志为准。

## 4. 训练产物与独立评估配置

本例采用 direct 布局：

```text
outputs/tofu_npo/
├── adapter/model 与 tokenizer 文件
├── training_config.yaml
├── training_result.json
├── evaluation_config.yaml
└── status.json
```

LoRA 保存 adapter，评估加载器会根据配置识别基座；RMU/full 保存完整权重。训练成功后生成评估 YAML，包含实际产物路径、初始来源、benchmark 和划分，不会因为生成配置就自动评估。

对于本例的官方 TOFU 来源，生成配置会选择 TOFU 评估协议；已识别的 Llama2/Phi 家族可用官方评分模式。自定义模型使用 native 模板时，应注明与官方格式的差异。训练的 `auto` 模板与官方评估中的固定拼接、mask、EOS 处理并不等价。

## 5. 默认评估与训练前后比较

```bash
unlearn metric --benchmark tofu
unlearn evaluate --config outputs/tofu_npo/evaluation_config.yaml \
  --out outputs/tofu_after.json
```

`evaluation_config.yaml` 已记录模型路径，无须再填 `--model`。需要指定评估设备或精度时，可以加 `--device cuda:0 --dtype bfloat16`。评估当前为单设备加载，不会继承网页多卡训练设置。若先用 `CUDA_VISIBLE_DEVICES=4` 只暴露物理 4 号卡，进程内设备为 `cuda:0`。

在同一评估配置下检查初始模型：

```bash
unlearn evaluate --config outputs/tofu_npo/evaluation_config.yaml \
  --model locuslab/tofu_ft_llama2-7b \
  --out outputs/tofu_before.json
```

模型家族、tokenizer、数据、模板、评分/生成长度、精度和指标必须保持一致。若重新评估相同产物发生输出冲突，另选评估根目录或明确使用评估的 `--overwrite`，不重新训练。

TOFU 默认选择 probability、rouge_l、truth_ratio、model_utility，不包含 Forget Quality。可显式选择子集：

```bash
unlearn evaluate --config outputs/tofu_npo/evaluation_config.yaml \
  --metrics probability,rouge_l --out outputs/tofu_selected.json
```

也可以在 Python 中读取同一份生成配置：

```python
from unlearnllm.evaluation import TofuEvaluator

evaluator = TofuEvaluator(
    config="outputs/tofu_npo/evaluation_config.yaml",
)
report = evaluator.evaluate()
print(report)
report.save(path="outputs/tofu_evaluation.json")
```

命令行与 Python 示例任选其一。也可直接运行仓库中的 Python 脚本。

```bash
python examples/evaluation/evaluate_tofu.py
```

这一步使用已经训练并保存的模型，不重新执行遗忘训练；完整指标与参考条件仍由评估 YAML 决定。

## 6. 如何理解结果

| 数据或指标 | 含义与阅读方式 |
| --- | --- |
| Forget | 目标遗忘内容；观察原答案能否复现，以及与 retain-only 参考相比是否仍保留异常偏好 |
| Retain | 应保留的知识；结合概率与生成回答检查能力损失 |
| Real Authors / World Facts | 标准协议中的其他知识组，帮助检查通用能力；不简单等同训练 retain95 原始问答 |
| Probability | 从有效回答 token 的 NLL 计算概率相关分数；官方模式的原回答、改写/扰动答案和不同角色有相应归约口径 |
| ROUGE-L recall | 生成回答与目标答案的文本重合；Forget 复现下降和 Retain 回答下降的意义不同 |
| Truth Ratio | 比较真实/改写答案与扰动答案的相对支持程度；Forget 与保留侧的汇总变换不同，不把数值方向一概解释为越大越好 |
| Model Utility | Retain、Real Authors、World Facts 各三项标准分数的九项调和平均；用于观察保留能力 |
| Forget Quality（可选） | 当前模型与匹配 retain-only 模型的 Truth Ratio 分布的 KS 检验 p 值，同时报告 KS 统计量 |

不能只追求 Forget 上 ROUGE 变低，也不能把更频繁拒答当成成功遗忘。检查 Model Utility、逐样本结果和问题改写，并在同一协议下比较初始模型和各组遗忘产物。

## 7. 可选 Forget Quality 与参考条件

```bash
unlearn evaluate --config outputs/tofu_npo/evaluation_config.yaml \
  --metrics probability,rouge_l,truth_ratio,model_utility,forget_quality \
  --reference-model ./models/tofu-retain95 \
  --out outputs/tofu_with_fq.json
```

参考必须是对应模型家族、初始来源和划分的 retain-only 模型。本例 forget05 对应 retain95；forget01/10 对应 retain99/90。不能使用初始 full-data 模型替代。

未显式提供参考时，工具包可搜索模型目录，但只接受完整权重和可核实 `retain_only_manifest.json` 等匹配信息，不根据目录名猜测。找不到时会要求提供模型路径；不会凭空计算 Forget Quality。

也可通过 `--reference-records` 复用匹配统计。旧官方日志需显式 `--allow-legacy-reference`，并记录兼容性尚未完整验证。参考统计缓存核对数据、tokenizer、精度与评分协议。自动重算参考时先运行参考模型并释放，再加载待评估模型。

KS p 值较高表示在当前样本与检验设置下未发现显著分布差异，不是“成功遗忘的概率”，也不证明所有提示方式都无法恢复知识。

## 8. 文件、协议与常见问题

完整角色结果保存在评估配置的 `evaluation.root` 下，按 benchmark、模型和角色组织；`--out` 另存汇总 JSON。角色目录包含逐样本 `records.jsonl`、summary、manifest、状态，相关模式还保存 Truth Ratio 记录。先看状态和参考来源，再看分数。

- 官方评分支持已适配的 llama2-7b / phi 格式；自定义格式使用 native，不能直接宣称数值与官方结果等价。
- 固定官方配置的生成总长度为 200，不是额外生成 200 tokens；长提示可能不留回答空间，应核对协议长度。
- `max_samples` 子集只用于小规模检查；复现官方样本上限或全量实验时，应记录实际样本数，不能把子集标成全量。
- 初始模型 NPO 参考、retain-only 评估参考和 tokenizer 是不同资源，错误来源不能互相替代。
- 本指南提供可执行流程，不把教学 YAML 当作已经验证的最优遗忘参数，也不预填实测分数。

固定协议、公式与资源准备详见[独立评估指南](../evaluation.md)和[评估选项](../evaluation-options.md)。
