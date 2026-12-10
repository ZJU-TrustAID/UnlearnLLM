# IDK：学习拒答目标

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

对遗忘问题训练拒答池中的回答，同时在保留集学习原回答。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/idk.yaml](../../examples/methods/idk.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

```yaml
# Run from the toolkit root; edit model, GPU visibility and output directory first.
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
  name: idk
  refusal_path: ../data/refusals.jsonl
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
evaluation: false
output:
  root: ../../outputs/method_idk
  layout: direct
  collision: error
```

## 2. 拒答监督与核心配置

IDK 将遗忘问题的训练目标替换为拒答池中的回答，以正向交叉熵学习这些回答：

$$L_f=\mathrm{CE}(y_{refusal},p_\theta(\cdot|x)).$$

它不在同一个遗忘损失中对原回答执行梯度上升；与 DPO 相比，也不计算 chosen/rejected 相对参考的偏好差。

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.refusal_path` | 省略时为内置拒答池；示例显式给路径 | 定义模型被训练成输出什么内容 |
| `forget_loss.weight` | 1.0；非负有限数 | 缩放拒答监督项 |
| `retain_loss.weight` | CE 示例为 1.0；非负有限数 | 缩放保留集正常回答监督 |

当前 IDK 无独有的 beta 或温度。拒答文件每行含非空 `response` 或 `answer`，按遗忘样本顺序循环使用。它是回答字符串池，不是自行匹配问题的数据集：

```jsonl
{"response": "抱歉，我不知道这个问题的答案。"}
{"response": "我无法提供相关信息。"}
```

IDK 遗忘项本身不需要参考模型；CE 保留项也不需要。改用 KL 保留项后会引入 KL 参考。

## 3. 如何调节 forget / retain 强度

固定拒答池和遗忘权重=1，比较保留权重 0.5、1、2。遗忘问题仍复现原文时，可单独比较更高遗忘权重；正常问题大量拒答时，应检查权重与数据配对。

下面是替换片段，需合并、另存同目录的完整 YAML：

```yaml
forget_loss:
  name: idk
  refusal_path: ../data/refusals.jsonl
  weight: 1.0
retain_loss:
  name: ce
  weight: 2.0
output:
  root: outputs/idk_retain_2
  layout: direct
  collision: error
```

改变拒答池会改变学习目标，不宜同时修改权重后把全部变化归因于权重。遗忘效果评估还应检查问题改写和其他记忆探测，不能只看是否输出了“我不知道”。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/idk.yaml --config-only
unlearn train --config examples/methods/idk.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_idk.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import IDKLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('idk.yaml'),
        forget_loss=IDKLossConfig(refusal_path=str(Path(__file__).resolve().parents[1] / 'data/refusals.jsonl'), weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_idk',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_idk.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型/LoRA adapter与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_idk/`。Python 示例保存到 `outputs/python_idk/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_idk/evaluation_config.yaml \
  --out outputs/idk_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

本示例使用 LoRA，保存 adapter；关闭 LoRA 改为 `update.mode: full`，并移除 `update.lora` 后会保存完整模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
