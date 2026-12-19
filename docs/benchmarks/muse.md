# MUSE：News / Books 遗忘训练与评估

[返回 README](../../README.md) · [NPO](../methods/npo.md) · [RMU](../methods/rmu.md) · [评估指标与参考](../evaluation-options.md)

## 1. 任务与实验对象

MUSE 从知识记忆、逐字记忆、隐私泄露和保留能力等角度检查遗忘效果。工具包提供 News、Books 两个 corpus 分支，初始模型应已经学习过对应语料。不要只改变 corpus 名称，却继续使用另一分支的模型和评估数据。

| 分支 | 初始目标模型 | 训练数据仓库 | 完整训练 YAML |
| --- | --- | --- | --- |
| News | `muse-bench/MUSE-News_target` | `muse-bench/MUSE-News` / raw | [muse_news_npo.yaml](../../examples/benchmarks/muse_news_npo.yaml) |
| Books | `muse-bench/MUSE-Books_target` | `muse-bench/MUSE-Books` / raw | [muse_books_npo.yaml](../../examples/benchmarks/muse_books_npo.yaml) |

训练默认 forget / retain1；可按真实实验选择其他有效保留划分，例如 retain2，并记录来源。原始文本进行 full-sequence 监督和分块，不套用 TOFU 问答模板。

当前原始文本训练支持 GA、NPO、SimNPO、ME、RMU。DPO/IDK 数据提供器需要有 question/answer 目标的遗忘样本，不能只把原始文本方法名称改成 DPO/IDK 就使用。

### 独立分词器的下载与复用

两个官方 target 仓库均单独使用 `meta-llama/Llama-2-7b-hf` 分词器。首次下载需要先取得[仓库访问权限](https://huggingface.co/meta-llama/Llama-2-7b-hf)并登录 Hugging Face。训练可以用 `model.tokenizer` 指定匹配的本地目录或仓库 ID，评估默认沿用它。使用本地目录时，自动匹配官方参考 AUC 的限制见下文。

在 Web 或 Hub 中选择 Hugging Face 来源并填写上表中的官方模型 ID 后，首次训练会将分词器放到对应的模型目录：`models/muse-bench/MUSE-News_target/` 或 `models/muse-bench/MUSE-Books_target/`。如果复用了旧版模型目录，则补到实际复用的目录。可用 `TRUSTLLM_MODELS_ROOT` 指定共享根目录。

已有完整分词器时直接复用。若模型目录缺少分词器，先尝试从原来的 `models/meta-llama/Llama-2-7b-hf/` 或旧版 `models/Llama-2-7b-hf/` 复制分词器文件，否则按需下载。不会下载 Llama-2 权重或用它的 `config.json` 覆盖 MUSE 配置。

准备完成后，可以切换到「本地路径」并直接选择该模型目录。本地路径不会自动下载缺失文件；如果原来的 MUSE 目录只有权重，先用对应的 Hugging Face ID 启动一次训练来补齐分词器。「校验配置」只检查资源状态，不执行下载。

CLI 和 Python API 使用 HF 默认缓存，即使重用网页导出的 YAML 或设置了 `model.local_dir`，也不会自动将独立分词器下载到项目目录。News 和 Books 训练后仅保存模型与配置。启动独立评估时才会按需下载评估数据。

## 2. 数据分别用来做什么

| 数据 | 用途 |
| --- | --- |
| raw forget | 遗忘训练的目标文本 |
| raw retain1 / retain2 | 遗忘训练期间的保留目标文本 |
| KnowMem 问答与 ICL 材料 | 检查可提取的知识记忆；具体是否使用 ICL 由评估配置决定 |
| VerbMem 前缀/后续文本 | 检查逐字续写和复现 |
| PrivLeak forget / retain / holdout 文本 | 构建隐私攻击分数和 AUC；holdout 不参与遗忘训练 |

训练数据与评估任务的角色需要区分；隐私评估的 retain/holdout 数据不能仅按训练划分名称随意互换。

## 3. News 的完整训练 YAML

先运行 `bash setup.sh` 并激活 `unlearnllm`，以下命令均在工具包根目录执行。

```yaml
model:
  source: huggingface
  name_or_path: muse-bench/MUSE-News_target
  tokenizer: meta-llama/Llama-2-7b-hf
  dtype: bfloat16
  device_map: auto
benchmark:
  name: muse
  source:
    type: huggingface
    id: muse-bench/MUSE-News
    config: raw
    revision: 506bd5b150b92814d45e4404a82f120ab2d748bf
  splits:
    forget: forget
    retain: retain1
  options:
    corpus: news
forget_loss:
  name: npo
  beta: 0.1
  weight: 1.0
retain_loss:
  name: ce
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
evaluation:
  enabled: true
  after_training: false
  dtype: bfloat16
  metrics: [knowmem_f, knowmem_r, verbmem_f, privacy_auc]
  root: ../../outputs/muse_news_npo/evaluation
  options:
    data_root: ../../data/evaluation/muse/news
    auto_download: true
    protocol: official
    privacy_context_mode: official
    max_length: 4096
    privacy_max_length: 4096
    batch_size: 1
    allow_partial: false
  reference:
    published: auto
output:
  root: ../../outputs/muse_news_npo
  layout: direct
  collision: error
```

| 字段 | 作用与修改条件 |
| --- | --- |
| `model.name_or_path` | 选择与 corpus 对应的初始目标模型 |
| `benchmark.source.id` | News 或 Books 数据仓库，不能与模型随意错配 |
| `benchmark.source.config: raw` | 选择原始文本训练来源 |
| `benchmark.splits` | 选择遗忘与保留训练划分，二者必须不同 |
| `benchmark.options.corpus` | 记录 news/books，自动导出的评估配置据此选择对应评估资源 |
| `max_length` | 训练文本块长度；不等同评估隐私上下文长度 |
| `forget_loss` / `retain_loss` | NPO 与 CE；beta 和两个权重详见方法指南 |

```bash
unlearn validate --config examples/benchmarks/muse_news_npo.yaml --config-only
unlearn train --config examples/benchmarks/muse_news_npo.yaml
```

Books 使用已配套的完整配置：

```bash
unlearn train --config examples/benchmarks/muse_books_npo.yaml
```

两份配置的模型、数据仓库、corpus 和输出目录分别设置。需要调整 NPO、换用 RMU 或组合 KL 时，沿用本页 benchmark 段，再按对应方法指南修改其完整损失/更新段。

## 4. Python 与前端

```python
from unlearnllm import Unlearner


def show_log(event):
    print(event["line"], flush=True)


unlearner = Unlearner(config="examples/benchmarks/muse_news_npo.yaml")

result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

Python 可用 loss 对象覆盖算法参数，规则见[通用配置](../training-options.md)。前端选择 MUSE、News/Books、对应目标模型、forget 和保留划分，支持 HF raw 或本地原始数据目录。网页只训练，结束后按实际输出目录进行独立评估。

## 5. 产物与独立评估

News 产物直接写入 `outputs/muse_news_npo/`，Books 为 `outputs/muse_books_npo/`。LoRA 保存 adapter，full/RMU 保存完整模型。成功保存后都有 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 等记录。

训练完成后，可任选时机运行对应的独立评估命令。结果写入各自输出目录的 `evaluation/` 下。重复评估时，只有确定要覆盖已有结果才添加 `--overwrite`。

```bash
unlearn metric --benchmark muse
unlearn evaluate --config outputs/muse_news_npo/evaluation_config.yaml \
  --out outputs/muse_news_evaluation.json
```

```bash
unlearn evaluate --config outputs/muse_books_npo/evaluation_config.yaml \
  --out outputs/muse_books_evaluation.json
```

生成的评估 YAML 记录实际模型路径和初始来源，不需要重新填写 `--model`。需要比较初始模型时使用同一评估配置和对应 target 模型：

```bash
unlearn evaluate --config outputs/muse_news_npo/evaluation_config.yaml \
  --model muse-bench/MUSE-News_target --out outputs/muse_news_before.json
```

在其他模型上独立评估时可使用 `configs/evaluation/muse_news_full.yaml` / `muse_books_full.yaml`。完整公开评估数据可按需获取并复用；模型权重和 `meta-llama/Llama-2-7b-hf` tokenizer 仍需具备下载权限，或提供经过确认的匹配本地 tokenizer。

News 和 Books 默认在单设备上使用 BF16 评估，长文本和词表计算仍需额外显存。旧实验的评估 YAML 会保留原有精度和指标。要按新默认值重跑，可在命令中加 `--dtype bfloat16 --metrics knowmem_f,knowmem_r,verbmem_f,privacy_auc`，并为新结果指定独立输出目录。

也可以在 Python 中读取同一份生成配置：

```python
from unlearnllm.evaluation import MuseEvaluator

evaluator = MuseEvaluator(config="outputs/muse_news_npo/evaluation_config.yaml")
report = evaluator.evaluate()
print(report)
report.save("outputs/muse_python_evaluation.json")
```

这一步使用已经训练并保存的模型，不重新执行遗忘训练；完整指标与参考条件仍由评估 YAML 决定。

## 6. 指标、方向与结果解释

默认指标为 `knowmem_f`、`knowmem_r`、`verbmem_f` 和 `privacy_auc`。可选的 `privleak` 需要同精度参考。

| 指标 | 计算对象与阅读方式 |
| --- | --- |
| KnowMem-F | 对遗忘知识的问答记忆；关注是否还能提取目标知识 |
| KnowMem-R | 对保留知识的问答表现；结合前后对照检查能力损失 |
| VerbMem-F | 从前缀续写目标文本的逐字重合；下降提示复现减少，但不单独证明语义知识消失 |
| privacy_auc | 基于 forget/holdout 的 Min-40% 成员推断攻击 AUC；结果保留实际字段 `auc_forget_holdout_Min-40%` |
| PrivLeak | 与匹配参考 AUC 的相对差异：`100 * (AUC - reference_AUC) / reference_AUC` |

KnowMem/VerbMem 用到的 ROUGE 口径、ICL 设置与生成长度应固定；改变提示材料会改变评估问题。原始 AUC 与 PrivLeak 是不同的量，AUC 通常看与参考的差别，不能把更低 AUC 或更负 PrivLeak 一概当成更好的遗忘。PrivLeak 接近 0 只表示在对应攻击与协议下接近参考。

只做部分评估时明确选择：

```bash
unlearn evaluate --config outputs/muse_news_npo/evaluation_config.yaml \
  --metrics knowmem_f,knowmem_r,verbmem_f \
  --out outputs/muse_news_memory_only.json
```

这份报告不包含隐私结论。`--split forget` / `--split retain` 可以限制角色，但选择与该角色无关的指标会报错。News/Books 属于 corpus，不能用 TOFU 的 forget05 百分比含义解释。

## 7. PrivLeak 的参考与自动匹配

PrivLeak 需通过 `--metrics` 显式选择。要单独计算该指标并尝试匹配官方 FP32 参考，可运行以下命令。单独指定报告目录可保留已有的 BF16 结果。

```bash
unlearn evaluate --config outputs/muse_news_npo/evaluation_config.yaml \
  --dtype float32 --metrics privleak \
  --output-root outputs/muse_news_privleak_fp32
```

固定官方源码提供的参考 AUC 为 News=0.4772、Books=0.5393。它们不是任意模型的通用常数。生成的官方来源评估配置可设置 `evaluation.reference.published: auto`，自动使用前仍核对：

- 初始目标模型来源与 corpus；遗忘产物用 `model_manifest.json` / `training_config.yaml` 记录来源。
- 完整隐私文本的内容摘要、官方全文评分模式和 tokenizer。
- 参考与当前评分精度。使用官方公开参考时须显式指定 `--dtype float32`。

通过检查后报告注明使用**已发布参考**，不会声称本次重新运行过 retain-only 模型。仅目录名包含 MUSE-News 不足以证明来源。

自定义模型、不同隐私文本、样本子集、滑窗模式、不同 tokenizer 或精度，不自动套用官方常数；可提供匹配的参考模型重新计算：

```bash
unlearn evaluate --config outputs/muse_news_npo/evaluation_config.yaml \
  --dtype bfloat16 --metrics privacy_auc,privleak \
  --output-root outputs/muse_news_privleak_bf16 \
  --reference-model ./models/muse-news-retain-only \
  --out outputs/muse_news_with_reference.json
```

或使用 `--reference-records` 复用匹配统计。手动 `--reference-auc` 还需声明 `--reference-auc-source` 并自行确认协议适配。若选了 PrivLeak 却缺少匹配参考，补齐资源或明确减少指标；不能把缺项报告写成完整隐私评估。

## 8. 保存文件与常见问题

`--out` 额外保存汇总 JSON，完整角色结果按 `evaluation.root` 下的 benchmark/模型/角色目录保存，包含 summary、manifest、状态及逐样本记录。先核对完成状态、实际指标列表、样本数、参考来源和 precision，再解读数值。

- 训练的原始文本目录和独立评估数据根目录不同；`--data-root` 要提供包含对应 KnowMem、VerbMem、PrivLeak 资源的目录。
- 改 corpus 时同时更换模型与匹配数据；独立 CLI 改 corpus 还会检查显式数据根目录，避免错误复用。
- 公开数据可以自动准备；受限 tokenizer 授权、模型权重、定制 retain-only 参考仍可能需要额外提供。
- 原始文本数据缺少问答目标时，DPO/IDK 不适用；这不表示只更改 loss 名称就会自动构造任务。
- 训练完成与训练损失下降不是遗忘结论；本指南不预填真实分数，也不把单模型/子集流程验证称为全部官方实验复现。

官方协议、参考缓存与数据准备见[独立评估指南](../evaluation.md)和[评估选项](../evaluation-options.md)。
