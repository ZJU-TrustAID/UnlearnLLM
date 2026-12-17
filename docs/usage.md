# Unlearning Toolkit 使用指南

## 1. 环境配置

在工具包根目录执行：

```bash
bash setup.sh
conda activate unlearnllm
```

CLI 和 Python API 直接加载本地路径。使用 Hugging Face ID 时，模型和独立分词器默认使用 HF 缓存。显式指定 `model.local_dir` 只影响模型权重的下载位置。

Web 和 Hub 在训练及随后的评估中优先复用共享 `models/` 下的模型和独立分词器。可用 `TRUSTLLM_MODELS_ROOT` 指定共享目录。分词器可以单独存放，无需同目录下的模型权重。详见 [MUSE 下载与复用](benchmarks/muse.md)。

`gpus` 对应物理可见卡列表；空列表继承进程 `CUDA_VISIBLE_DEVICES`。选择多卡时可在 model 中设置 `device_map: auto`；模型分配不等于分布式训练。使用与数据集相匹配的已学习过相关数据的 checkpoint，才能讨论遗忘效果。

## 2. 命令行调用：训练只从 YAML 读取配置

```bash
unlearn train --config examples/train_npo.yaml
unlearn train --config examples/train_rmu.yaml
```

先在 YAML 中填写模型、GPU、损失、学习率和输出目录。`unlearn train` 不支持命令行覆盖超参数、`--retrain` 或 `--overwrite`。输出目录默认拒绝覆盖；需要重复实验时改目录，或明确在 YAML 中设置 `output.collision: retrain` 自动选择 `_v2` 等目录。`overwrite` 会删除目标目录的旧产物，仅在明确需要时使用 YAML 设置。

两个可选辅助命令：

```bash
unlearn resolve --config examples/train_npo.yaml
unlearn validate --config examples/train_npo.yaml --config-only
```

`resolve` 仅展开配置和默认值，不训练、不加载模型；`validate --config-only` 检查配置及评估参数，不下载数据。省略 `--config-only` 会检查并按需下载数据，不加载模型权重。可以直接执行 train，训练开始前也会进行预检。

训练过程实时输出阶段和进度，结束摘要只显示“训练完成”和实际模型产物路径。不会额外生成一份重复的训练报告；模型目录继续保存 `training_config.yaml`、`training_result.json`、状态、指标和模型/adapter。日志保留用于检查，训练损失不等于遗忘效果。

公共简写 YAML 和原有嵌套 YAML 都支持：

```yaml
model: locuslab/tofu_ft_llama2-7b
benchmark: tofu
forget_loss:
  name: npo
  beta: 0.1
retain_loss:
  name: kl
  temperature: 1.0
  weight: 1.0
learning_rate: 0.00002
gpus: [4, 5]
output_dir: outputs/npo_example
```

设备编号只是示例，应填写自己可用设备。相对模型和数据路径以 YAML 所在目录为基准；输出目录相对于启动目录，沿用原约定。

## 3. Python 代码调用

### 从 YAML 加载并逐项覆盖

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

### 直接传入损失对象

```python
from unlearnllm import Unlearner
from unlearnllm.losses import NPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


unlearner = Unlearner(
    model="/path/to/model",
    benchmark={
        "name": "tofu",
        "splits": {"forget": "forget05", "retain": "retain95"},
        "options": {"prompt_template": "auto"},
    },
    learning_rate=2e-5,
    forget_loss=NPOLossConfig(beta=0.1),
    retain_loss=CELossConfig(weight=1.0),
    gpus=[4, 5],
    output_dir="outputs/python_npo",
)

result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

也可以一键读取配置并覆盖指定参数：

```python
unlearner = Unlearner(
    config="examples/train_npo.yaml",
    learning_rate=1e-5,
    retain_loss=None,
)
```

优先级为显式 Python 参数、YAML、方法默认值。未指定沿用 YAML；显式 None 禁用保留项；0、False 等显式值仍覆盖。loss 对象整体替换对应损失组，不保留旧 loss 的特有参数。配置解析和兼容性检查先于模型加载。`unlearner.config` 查看最终配置，`save_config(path)` 保存可复现的 YAML。

支持 `GALossConfig`、`NPOLossConfig`、`SimNPOLossConfig`、`MELossConfig`、`DPOLossConfig`、`IDKLossConfig`、`RMULossConfig`；普通方法的 retain 选择 `CELossConfig`、`KLLossConfig` 或 None。DPO 对象使用 `chosen_path`，IDK 使用 `refusal_path` 提供自定义回答文件；未提供时使用内置拒答池。

### RMU 的固定保留项

```python
from unlearnllm.losses import RMULossConfig

unlearner = Unlearner(
    model="/path/to/model",
    benchmark="tofu",
    forget_loss=RMULossConfig(
        layers=[5, 6, 7],
        steering_coeff=1.0,
        retain_weight=2.0,
    ),
    learning_rate=2e-5,
)
```

`retain_weight` 是固定 retain MSE 的权重，与 steering_coeff、LoRA alpha 不同。也可以用 Unlearner 的 `retain_weight` 显式覆盖。未传 retain_loss 时保持固定 MSE；`retain_loss=None`（YAML null，或字符串 none）完全禁用保留项并跳过对应数据。RMU 不接受任何显式的 retain loss 对象，包括 MSE 对象；只有内部固定 MSE 或禁用两种状态。

RMU 使用 native_local 指定层更新，不允许 LoRA/full；层号需递增、唯一且不越界，模型须具有匹配模块。普通方法不开放 activation_mse。YAML 明确指定 CE/KL 或 LoRA 后切换为 RMU，会报告冲突，不悄悄替换。

RMU 不使用 retain 时无需为其固定 MSE 构建参考；NPO/DPO 即使 retain=None，仍需其自身参考模型。原有复杂 `method.objective` 格式保留给底层组合；公共 loss 配置避免无意义的组合。

### 执行、取消与结果

高层 train 使用独立 worker，同一个 Unlearner 实例同时只执行一个任务。`on_event` 接收实际日志；可在回调或其他线程调用 `cancel()`，或者 Ctrl+C 中断。异常和取消均清理受管进程组；调用 `unlearner.close()` 也会停止当前任务。

返回 `TrainingResult` 只提供状态与产物/配置/日志路径，打印是简洁结束摘要。完整日志位于返回的 `log_path`，临时任务目录不会在失败后立即删除，便于诊断。原有 `Experiment` 和自定义引擎继续支持。

### 独立评估

```python
from unlearnllm.evaluation import BenchmarkEvaluator

evaluator = BenchmarkEvaluator.from_output("/path/to/training/output")
report = evaluator.evaluate()
print(report)
report.save("evaluation.json")
```

from_output 读取产物旁的 training_config.yaml 自动识别 benchmark、划分和模板，不猜测模型名称。评估所需参考仍须明确配置，不能自动把初始模型当重训练模型。训练默认不自动开启评估；若训练完直接 `unlearner.evaluate()`，默认使用这次训练产物。完整 TOFU/MUSE 指南见 [evaluation.md](evaluation.md)。

## 4. 独立在线演示

```bash
python web_demo/server.py --port 8770
```

访问 `http://127.0.0.1:8770`，无需启动 Hub。支持 `--host`、`--port`；原模块和命令入口保留。

独立页提供标题、重置、中英文切换；Hub 内嵌隐藏这条顶栏。主体继续采用训练工作台，环境、方法、数据、参数、输出、执行和日志按流程展示；普通方法可选 CE/KL/禁用；网页 RMU 固定 MSE，不提供禁用，保留权重独立调整。CLI/Python 的显式 null/None 禁用仍保留。

刷新恢复表单并重新查询已有任务，不重新提交训练。重置只恢复本工具的表单，不删除模型、终止任务或清空其他工具数据；运行中禁用重置。清空日志、停止训练分别操作。窄屏改为单列，日志区内部滚动。

方法区域直接选择方法，配置说明与逐方法 YAML 见 [README 方法索引](../README.md#遗忘损失-forget_loss)。

这不是模拟训练回放；选择示例 YAML 或填写表单后，只有点击开始才执行真实训练。服务退出会清理它管理的训练进程。

终端的应用提示、进度和报告标题统一使用英文，独立于网页界面语言。用户输入、模型回答和解释原文保持不变，完整 JSON 不做翻译。


评估指标可通过 `unlearn metric --benchmark tofu` 或 `unlearn metric --benchmark muse` 查询。TOFU 默认不计算 Forget Quality；评估仅提供 CLI/Python，前端只保留训练。完整流程见 [评估指标与参考资源](evaluation-options.md)。

训练成功后自动保存 `evaluation_config.yaml`，可用 `unlearn evaluate --config <run>/evaluation_config.yaml` 评估。`--task`、`--split`、`--metrics` 可显式指定任务、划分和指标；旧结果用 `unlearn eval-config --from-output <run>` 补生成。详见 [评估配置自动生成](evaluation-options.md#0-直接使用训练生成的评估-yaml)。


逐方法 YAML 与核心算法参数见 [README 方法索引](../README.md#遗忘损失-forget_loss)，benchmark 完整操作见 [TOFU](benchmarks/tofu.md) / [MUSE](benchmarks/muse.md)，公共字段与优先级见 [training-options.md](training-options.md)。
