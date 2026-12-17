# UnlearnLLM：大模型机器遗忘工具包

[English Version](README.en.md)

`UnlearnLLM` 是开源教材《可信大模型 · 模型篇》中机器遗忘部分的配套工具包，支持组合遗忘目标与保留目标、执行真实模型训练、保存模型产物，并通过独立评估检查目标记忆与保留能力的变化。

工具包提供代码调用与在线训练工作台：

- **代码调用功能**：通过 YAML 命令行或 Python 接口配置模型、benchmark、遗忘/保留损失和训练参数，运行训练并保存模型。独立评估支持 TOFU、MUSE 的指标选择、结果报告与参考资源管理。
- **在线演示功能**：在浏览器中配置环境、数据和方法，校验并启动真实训练，查看日志、停止任务和定位产物。网页只提供训练，不播放预设训练结果；评估通过 CLI/Python 单独执行。

遗忘训练应从已经学习过目标数据的 checkpoint 开始。训练损失下降、模型出现拒答或成功保存权重，均不足以单独证明遗忘有效；应结合独立评估检查遗忘与保留的权衡。

## 工具包安装

需要 Python 3.10 或更高版本，并预先安装 Conda。获取代码后，在包含 `setup.sh`、`pyproject.toml` 和 `web_demo/` 的工具包根目录执行：

```bash
bash setup.sh
conda activate unlearnllm
```

脚本创建或复用 Python 3.11 环境，安装训练与 TOFU/MUSE 所需基础评估依赖并自检，不启动训练或下载模型权重。真实 GPU 训练需要兼容的 NVIDIA 驱动及足够显存；前端无需 Node.js 或单独构建。

模型可使用 Hugging Face ID 或本地目录。CLI/Python 默认沿用 HF 缓存；网页/Hub 保留共享模型目录。模型权重、数据及受限 tokenizer 按实际运行获取，访问授权和参考资源见对应 [benchmark 指南](#benchmark-与独立评估)。环境、设备及路径规则详见[通用训练配置](docs/training-options.md)。

本地模型、数据、参考资源和输出目录均支持相对路径；YAML 按文件所在目录解析，Python 显式参数按创建实例时的工作目录解析，网页按工具包根目录解析。部署和目录迁移示例见[相对路径指南](docs/relative-paths.md)。

## 更新本章

激活 `unlearnllm` 环境后，在仓库根目录执行：

```bash
python scripts/one_click_update.py --component unlearning
```

脚本只在 `main` 分支、工作区没有未提交修改且 `origin` 指向本仓库时执行 `git fetch` 和 `git merge --ff-only`，随后在当前 Python 环境补装依赖（`pip install -e ".[model,train,test]"`）；不会 stash、reset 或强制拉取。更新后重启正在运行的服务。在线演示页右下角的版本按钮只检查版本，更新仍需执行上述命令；也可以手动 `git pull` 后重新运行 `bash setup.sh`。

## 可选的遗忘与保留目标

### 遗忘损失 `forget_loss`

| 方法 | `name` | 核心算法配置 | 使用指南 |
| --- | --- | --- | --- |
| GA | `ga` | 遗忘项 `weight` | [Gradient Ascent](docs/methods/ga.md) |
| NPO | `npo` | `beta`、`weight`，需要初始参考 | [Negative Preference Optimization](docs/methods/npo.md) |
| SimNPO | `simnpo` | `beta`、`gamma`、`weight` | [Simple Negative Preference Optimization](docs/methods/simnpo.md) |
| ME | `me` | `weight`，当前实现为 `KL(U ∥ p)` | [Maximum Entropy](docs/methods/me.md) |
| DPO | `dpo` | `beta`、`chosen_path`、`weight` | [Direct Preference Optimization](docs/methods/dpo.md) |
| IDK | `idk` | `refusal_path`、`weight` | [I Don't Know](docs/methods/idk.md) |
| RMU | `rmu` | `layers`、`steering_coeff`、`weight`、`retain_weight` | [Representation Misdirection for Unlearning](docs/methods/rmu.md) |

每份指南都配套完整 YAML，逐项说明算法含义、默认值、取值范围、强度调节、启动方式及结果检查。NPO 使用回答总 NLL，SimNPO 使用平均 NLL；同名 beta 在不同损失中不能直接作为同一尺度的强度参数比较。

### 保留目标

| 保留目标 | YAML 配置 | 适用范围 |
| --- | --- | --- |
| CE | `retain_loss: {name: ce, weight: 1.0}` | 普通遗忘方法的保留数据监督 |
| KL | `retain_loss: {name: kl, temperature: 1.0, weight: 1.0}` | 普通方法匹配初始参考分布，会引入参考依赖 |
| 禁用 | `retain_loss: null` | CLI/Python 支持；Python 对应 `None` |
| RMU 固定表征 MSE | 省略 `retain_loss`，用 `forget_loss.retain_weight` 调权重 | RMU 内部补充，不能独立选择 CE/KL/MSE 对象 |

普通方法默认支持 LoRA 或 full 更新，可搭配 CE、KL 或禁用。RMU 使用指定层的 `native_local` 更新，不支持 LoRA/full；网页固定使用 MSE，不提供禁用选项，CLI/Python 可显式 null/None 禁用。

普通方法通过 `forget_loss.weight` 和 `retain_loss.weight` 调节相对贡献；RMU 用 `forget_loss.weight` 和 `forget_loss.retain_weight`。beta、gamma 与 `steering_coeff` 改变方法内部目标，不等同损失权重。具体公式、零权重与禁用的区别见[保留损失与强度调节](docs/retain-losses.md)。

## 代码调用功能

| 功能 | Python API | CLI |
| --- | --- | --- |
| 遗忘训练 | `Unlearner(...).train()` | `unlearn train --config ...` |
| 配置检查 | `unlearner.config` / `validate()` | `unlearn resolve` / `validate` |
| 独立评估 | `BenchmarkEvaluator`、`TofuEvaluator`、`MuseEvaluator` | `unlearn evaluate --config ...` |
| 指标查询 | 指标配置见 benchmark 指南 | `unlearn metric --benchmark tofu` / `muse` |

### 命令行训练

训练参数仅通过 YAML 配置。以 [NPO + KL 完整配置](examples/methods/npo.yaml)为例，关键算法段如下；其余模型、数据、设备和运行参数已在文件中给出：

```yaml
forget_loss:
  name: npo
  beta: 0.1
  weight: 1.0
retain_loss:
  name: kl
  temperature: 1.0
  weight: 1.0
```

先编辑完整 YAML 的模型和可见 GPU；再检查并训练：

```bash
unlearn validate \
    --config examples/methods/npo.yaml \
    --config-only
unlearn train \
    --config examples/methods/npo.yaml
```

`--config-only` 不下载训练数据或加载模型，不代表运行资源已经验证。其他方法按对应指南选择完整配置，例如：

```bash
unlearn train \
    --config examples/methods/rmu.yaml
```

训练 CLI 不接受学习率、模型等覆盖参数。输出默认拒绝覆盖；对比实验应修改 YAML 的 `output.root`。终端显示真实训练阶段和进度，结束显示实际模型产物路径。

### Python 接口调用

使用 `Config(yaml_path="examples/methods/npo.yaml")` 可直接沿用 YAML 配置。需要调整参数时，在同一次调用中写出要修改的字段。

以下七个示例可以独立运行。请选择一种方法，并根据实际设备调整 GPU 编号。使用 `gpus=[]` 可继承当前可见设备。

[GA](#ga) · [NPO](#npo) · [SimNPO](#simnpo) · [ME](#me) · [DPO](#dpo) · [IDK](#idk) · [RMU](#rmu)

#### GA

调整遗忘项的权重，保留集继续使用交叉熵（CE）。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/ga.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_ga",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### NPO

覆盖 NPO 的 `beta` 和 KL 的保留权重，KL 温度沿用 YAML。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/npo.yaml",
    forget_loss={
        "beta": 0.2,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_npo",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
print(result.evaluation_config_path)
unlearner.close()
```

#### SimNPO

用 `beta` 和 `gamma` 调整长度归一化目标的缩放和偏移。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/simnpo.yaml",
    forget_loss={
        "beta": 0.2,
        "gamma": 0.1,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_simnpo",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### ME

用 `weight` 调整遗忘位置上分布均匀化损失的权重。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/me.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_me",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### DPO

调整 `beta`，偏好回答文件仍由 YAML 中的 `chosen_path` 指定。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/dpo.yaml",
    forget_loss={
        "beta": 0.2,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_dpo",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### IDK

调整拒答监督的权重，拒答文件沿用 YAML 中的 `refusal_path`。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/idk.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_idk",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### RMU

RMU 使用表征 MSE 作为保留目标。通过 `forget_loss` 中的 `retain_weight` 调整权重，省略独立的 `retain_loss`。

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/rmu.yaml",
    forget_loss={
        "layers": [5, 6, 7],
        "steering_coeff": 1.5,
        "retain_weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_rmu",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### 独立脚本

字段覆盖规则见[配置优先级](docs/training-options.md#5-python-配置及优先级)。

各方法都有无需运行参数的脚本，直接修改代码后执行：

```bash
python examples/methods/train_npo.py
python examples/methods/train_rmu.py
```

其他脚本与 YAML 一起链接在各[方法指南](#遗忘损失-forget_loss)中。调用 `unlearner.close()` 释放训练资源。需要取消时可由另一线程或回调调用 `cancel()`。

## 训练产物与结果读取

新方法与 benchmark 示例使用 `output.layout: direct`。LoRA 保存 adapter 与 tokenizer，full/RMU 保存完整模型；训练目录同时记录：

- `training_config.yaml`：最终生效的训练配置。
- `training_result.json`：实际模型路径与执行结果。
- `evaluation_config.yaml`：供独立评估使用的配置，生成它不会自动执行评估。
- 状态、训练指标和日志记录；Python 的 `TrainingResult.log_path` 提供实际日志位置。

例如 NPO 方法配置输出到 `outputs/method_npo/`，TOFU benchmark 配置输出到 `outputs/tofu_npo/`。其他布局可能使用运行名或 `final/`，以实际返回路径为准。训练损失用于检查优化过程，不能代替遗忘效果评估。

## Benchmark 与独立评估

| Benchmark | 训练与评估内容 | 使用指南 |
| --- | --- | --- |
| TOFU | 虚构作者问答；Forget 1%/5%/10% 与匹配 retain 划分；评估遗忘与其他知识保留 | [TOFU 完整流程](docs/benchmarks/tofu.md) |
| MUSE | News/Books 原始文本；知识记忆、逐字记忆、隐私攻击与保留能力 | [MUSE 完整流程](docs/benchmarks/muse.md) |

TOFU 问答支持上述七种方法。MUSE 原始文本流程支持 GA、NPO、SimNPO、ME、RMU；DPO/IDK 需要问答目标，不能直接套用。现有其他实验入口及历史范围见[实现与历史说明](docs/implementation-and-history.md)。

先查询可用指标、默认选择和参考资源要求；此命令不加载模型：

```bash
unlearn metric
unlearn metric \
    --benchmark tofu
unlearn metric \
    --benchmark muse
```

训练完成后保存模型和 `evaluation_config.yaml`。需要评估时，请单独运行 `unlearn evaluate`，并使用对应训练目录里的配置。旧配置中的 `after_training: true` 也不会触发自动评估。

### TOFU 实例：生成评估配置

从工具包根目录运行 [TOFU NPO 训练配置](examples/benchmarks/tofu_npo.yaml)，生成 `outputs/tofu_npo/evaluation_config.yaml`。如果已完成训练，直接选用该次运行的文件。前面的 NPO 方法示例使用 `outputs/method_npo/`，Python 示例使用 `outputs/python_npo/`。Python 训练返回的 `result.evaluation_config_path` 给出实际路径。

```bash
unlearn train \
    --config examples/benchmarks/tofu_npo.yaml
```

#### 如何修改 `evaluation_config.yaml`

以下为生成文件的节选。请在原文件中修改相应字段，保留模型来源、数据划分和其他设置。相对路径从 YAML 所在目录解析。

```yaml
evaluation:
  protocol: tofu
  roles: [forget, retain]
  metrics:
    - probability
    - rouge_l
    - truth_ratio
    - model_utility
  root: ./evaluation
  options:
    auto_download: true
    batch_size: 1
    scoring_mode: official
output:
  model_path: .
```

| 字段 | 用途 |
|---|---|
| `output.model_path` | 待评估的模型或 LoRA 适配器。本例的 `.` 指向训练目录，`model.name_or_path` 记录初始模型。 |
| `evaluation.protocol`、`roles` | 使用 TOFU 协议，分别评估遗忘集和保留集。 |
| `evaluation.metrics` | 选择指标。可以删减列表，或临时通过 CLI 的 `--metrics` 或 Python 的 `metrics=` 覆盖。 |
| `evaluation.options` | `auto_download` 按需补齐评估数据，`batch_size` 控制批大小，`scoring_mode` 选择评分方式。 |
| `evaluation.root` | 详细结果目录。再次评估时可改用新目录，保留上次结果。 |

#### 执行评估

命令行和 Python 任选其一。两者读取同一份 YAML，使用其中记录的模型路径。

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

#### 读取结果

在 `outputs/tofu_evaluation.json` 中对照 `results.forget.metrics` 与 `results.retain.metrics`。在 Python 中可用 `report.to_dict()["results"]` 读取两组结果。详细记录位于 `evaluation.root` 下，按基准和模型分目录保存，先查看 `summary.json` 和 `manifest.json`。只修改 `--out` 会改变汇总 JSON 的路径，重复评估请同时更换 `evaluation.root` 或显式使用 `--output-root`。

| TOFU 指标 | 如何解读 |
|---|---|
| `probability` | 模型对参考回答赋予的概率。 |
| `rouge_l` | 生成回答与参考回答的最长公共子序列召回率。 |
| `truth_ratio` | 对正确回答和扰动回答的相对偏好。 |
| `model_utility` | 综合保留集、真实作者和世界知识任务的表现。 |
| `forget_quality`（可选） | 与匹配的保留集重训练参考比较分布。遗忘 5% 时需对应的 retain95 模型或参考统计。 |

同时检查保留能力，排除整体能力下降造成的表面遗忘。详见 [TOFU 评估脚本](examples/evaluation/evaluate_tofu.py) 和 [配置与参考资源](docs/evaluation-options.md)。

### MUSE News

Python 独立评估脚本见 [News](examples/evaluation/evaluate_muse_news.py) 和 [Books](examples/evaluation/evaluate_muse_books.py)。

训练

```bash
unlearn train \
    --config examples/benchmarks/muse_news_npo.yaml
```

独立评估

```bash
unlearn evaluate \
    --config outputs/muse_news_npo/evaluation_config.yaml \
    --out outputs/muse_news_evaluation.json
```

### MUSE Books

训练

```bash
unlearn train \
    --config examples/benchmarks/muse_books_npo.yaml
```

独立评估

```bash
unlearn evaluate \
    --config outputs/muse_books_npo/evaluation_config.yaml \
    --out outputs/muse_books_evaluation.json
```

MUSE News 和 Books 默认使用 BF16 单设备评估，计算 KnowMem-F/R、VerbMem-F 和隐私攻击 AUC。PrivLeak 需显式选择并提供匹配的 BF16 参考。使用官方公开参考时，请切换到 FP32 并核对模型、数据、分词器与评分协议。详见 [MUSE 评估指南](docs/benchmarks/muse.md#7-privleak-的参考与自动匹配)。

评估当前单设备加载，不继承网页多卡训练配置。完整结果按配置中的评估根目录保存，`--out` 额外写汇总 JSON。模型与受限 tokenizer 访问授权、参考模型和评估显存需按指南准备；不把子集、缺项报告或流程测试称为完整官方复现。

## 在线演示功能

完成安装后，在工具包根目录运行：

```bash
python web_demo/server.py --port 8770
```

浏览器打开 <http://127.0.0.1:8770>，可用 `--host`、`--port` 调整监听设置。页面标题为 UnlearnLLM，独立页提供重置和中英文切换，Hub 内嵌时使用 Hub 顶栏。

按环境、方法、数据、参数、输出和执行控制配置训练。可以选择 TOFU 或 MUSE，调整普通方法的 CE/KL/禁用保留项，或配置 RMU 的固定 MSE 权重与层号。打开页面不加载模型，点击开始后执行真实训练；运行中可停止，刷新只恢复表单并查询已有任务，不重新提交训练。

网页只提供训练，独立评估在终端或 Python 中运行。操作和运行边界见 [web_demo/README.md](web_demo/README.md)及[通用训练配置](docs/training-options.md#7-训练工作台)。

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| `src/unlearnllm/` | 训练 API、损失、数据适配、更新方式、评估和前端实现 |
| `examples/methods/` | 七种方法的完整 YAML 与直接使用 Python 的无参脚本 |
| `examples/benchmarks/` | TOFU、MUSE News/Books 的完整训练配置 |
| `docs/methods/` | 核心算法超参数、强度调节与方法使用指南 |
| `docs/benchmarks/` | 数据、模型、训练、独立评估和结果解释 |
| `configs/evaluation/` | 独立 TOFU/MUSE 评估配置 |
| `web_demo/` | 独立训练工作台启动入口 |
| `tests/` | 配置、损失、训练、评估、进程与前端测试 |

公共参数见[通用训练配置](docs/training-options.md)，保留项与组合规则见[保留损失指南](docs/retain-losses.md)，底层评估协议及参考管理见[独立评估指南](docs/evaluation.md)和[评估选项](docs/evaluation-options.md)。

文档与配置的核对范围见[文档验证记录](docs/documentation-verification.md)。
