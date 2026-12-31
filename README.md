# UnlearnLLM：大模型机器遗忘工具包

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[English Version](README.en.md)

`UnlearnLLM` 是开源教材《可信大模型 · 模型篇》中机器遗忘部分的配套工具包，支持组合遗忘目标与保留目标、执行真实模型训练、保存模型产物，并通过独立评估检查目标记忆与保留能力的变化。

工具包提供代码调用与在线训练工作台：

- **代码调用功能**：通过 YAML 命令行或 Python 接口配置模型、benchmark、遗忘/保留损失和训练参数，运行训练并保存模型。独立评估支持 TOFU、MUSE 的指标选择、结果报告与参考资源管理。
- **在线演示功能**：在浏览器中配置环境、数据和方法，校验并启动真实训练，查看日志、停止任务和定位产物。网页只提供训练，不播放预设训练结果；评估通过 CLI/Python 单独执行。

遗忘训练应从已经学习过目标数据的 checkpoint 开始。训练损失下降、模型出现拒答或成功保存权重，均不足以单独证明遗忘有效；应结合独立评估检查遗忘与保留的权衡。

## 工具包安装

请先安装 Git 和 Conda。工具包需要 Python 3.10 或更高版本，在终端运行以下命令。

```bash
git clone https://github.com/ZJU-TrustAID/UnlearnLLM.git
cd UnlearnLLM
bash setup.sh
conda activate unlearnllm
```

脚本创建或复用 Python 3.11 环境，安装训练与 TOFU/MUSE 所需基础评估依赖并自检，不启动训练或下载模型权重。真实 GPU 训练需要兼容的 NVIDIA 驱动及足够显存；前端无需 Node.js 或单独构建。

模型可使用 Hugging Face ID 或本地目录。CLI/Python 默认沿用 HF 缓存；网页/Hub 保留共享模型目录。模型权重、数据及受限 tokenizer 按实际运行获取，访问授权和参考资源见对应 [benchmark 指南](#模型评估)。环境、设备及路径规则详见[通用训练配置](docs/training-options.md)。

本地模型、数据、参考资源和输出目录均支持相对路径；YAML 按文件所在目录解析，Python 显式参数按创建实例时的工作目录解析，网页按工具包根目录解析。部署和目录迁移示例见[相对路径指南](docs/relative-paths.md)。

## 命令行调用

### 模型训练

训练参数仅通过 YAML 配置。以 [TOFU NPO + KL 完整配置](examples/benchmarks/tofu_npo.yaml)为例，关键算法段如下；其余模型、数据、设备和运行参数已在文件中给出：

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
    --config examples/benchmarks/tofu_npo.yaml \
    --config-only

unlearn train \
    --config examples/benchmarks/tofu_npo.yaml
```

`--config-only` 只检查配置，不下载数据或加载模型。训练完成后，`outputs/tofu_npo/` 中会保存模型或 LoRA 适配器、最终配置 `training_config.yaml`、记录模型路径的 `training_result.json` 和独立评估配置 `evaluation_config.yaml`。训练不会自动执行评估。重复训练时请修改 YAML 的 `output.root`。

### 独立评估

先查询 TOFU 支持的指标，再使用本次训练生成的配置评估模型：

```bash
unlearn metric \
    --benchmark tofu

unlearn evaluate \
    --config outputs/tofu_npo/evaluation_config.yaml \
    --out outputs/tofu_evaluation.json
```

默认使用 YAML 中的指标。要临时更换指标，可在评估命令中加上 `--metrics probability rouge_l`。打开 `outputs/tofu_evaluation.json`，对照 `results.forget.metrics` 和 `results.retain.metrics`。重复评估时，用 `--output-root` 指定新的详细结果目录，并更换 `--out` 文件名。

<details>
<summary>MUSE News / Books：命令行示例</summary>

选择一个语料，先训练，再用对应目录下的配置评估。运行前请确认已获得 [Llama 2 分词器访问权限](docs/benchmarks/muse.md)。可用 `unlearn metric --benchmark muse` 查询指标。

**MUSE News**

```bash
unlearn train \
    --config examples/benchmarks/muse_news_npo.yaml

unlearn evaluate \
    --config outputs/muse_news_npo/evaluation_config.yaml \
    --out outputs/muse_news_evaluation.json
```

**MUSE Books**

```bash
unlearn train \
    --config examples/benchmarks/muse_books_npo.yaml

unlearn evaluate \
    --config outputs/muse_books_npo/evaluation_config.yaml \
    --out outputs/muse_books_evaluation.json
```

</details>

## Python 接口调用

### 模型训练

使用 `Config(yaml_path="examples/benchmarks/tofu_npo.yaml")` 可直接沿用 YAML 配置。需要调整参数时，在同一次调用中写出要修改的字段。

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
    yaml_path="examples/benchmarks/tofu_npo.yaml",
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

各方法的独立训练脚本见[示例目录](examples/methods/)，参数合并规则见[配置优先级](docs/training-options.md#5-python-配置及优先级)。训练结束后用 `unlearner.close()` 释放资源。`result.model_path` 和 `result.log_path` 分别指向模型和训练日志。

### 独立评估

训练只生成 `evaluation_config.yaml`，不自动评估。以下示例读取上面 NPO 训练生成的文件。若选择了其他 TOFU 方法或更改了输出目录，请将 `config` 换成该次训练返回的 `result.evaluation_config_path`。

```python
from unlearnllm.evaluation import TofuEvaluator

evaluator = TofuEvaluator(
    config="outputs/python_npo/evaluation_config.yaml",
)
report = evaluator.evaluate()
results = report.to_dict()["results"]
print(results["forget"]["metrics"])
print(results["retain"]["metrics"])
report.save(path="outputs/python_evaluation.json")
```

`evaluate()` 默认使用 YAML 中的指标。若只计算两项指标，将该行换成 `report = evaluator.evaluate(metrics=["probability", "rouge_l"])`。重复评估时请更换 `evaluation.root` 和报告文件名。

独立评估脚本：[TOFU](examples/evaluation/evaluate_tofu.py) · [MUSE News](examples/evaluation/evaluate_muse_news.py) · [MUSE Books](examples/evaluation/evaluate_muse_books.py)。

## 可选的遗忘与保留目标

TOFU 问答支持全部七种方法。MUSE 原始文本支持 GA、NPO、SimNPO、ME 和 RMU；DPO 和 IDK 需要问答目标。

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

## 模型评估

在 `evaluation_config.yaml` 的 `evaluation.metrics` 中选择指标。配置方法和参考资源要求见[评估参数指南](docs/evaluation-options.md)。

| Benchmark | 默认指标 | 可选指标 | 使用指南 |
| --- | --- | --- | --- |
| TOFU | `probability`、`rouge_l`、`truth_ratio`、`model_utility` | `forget_quality` | [TOFU 评估指南](docs/benchmarks/tofu.md) |
| MUSE | `knowmem_f`、`knowmem_r`、`verbmem_f`、`privacy_auc` | `privleak` | [MUSE 评估指南](docs/benchmarks/muse.md) |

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

## 许可协议

本项目代码采用 [Apache License 2.0](LICENSE) 协议，另有声明的部分除外。第三方代码、模型和数据集遵循各自的许可协议。
