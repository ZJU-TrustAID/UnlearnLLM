# DPO：用偏好回答替代遗忘回答

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

用拒答/替代回答与原遗忘回答组成偏好对，优化相对初始参考的偏好。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/dpo.yaml](../../examples/methods/dpo.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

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
  name: dpo
  beta: 0.1
  chosen_path: ../data/refusals.jsonl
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
  root: ../../outputs/method_dpo
  layout: direct
  collision: error
```

## 2. 偏好目标与核心参数

这里的 DPO 用于机器遗忘：原遗忘回答作为 rejected，自定义拒答/替代回答作为 chosen。记

$$d_\theta=\log p_\theta(y^+|x)-\log p_\theta(y^-|x),\qquad L_f=-\mathbb E\log\sigma[\beta(d_\theta-d_{ref})].$$

序列对数概率采用有效回答 token 的总和；当前 DPO 不带 NPO 的 `2/beta` 外部缩放。同名 beta 因而不能直接套用 NPO 的梯度尺度结论。

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.beta` | 0.1；正有限数 | 缩放相对参考模型的偏好差，改变梯度幅度及饱和位置 |
| `forget_loss.chosen_path` | 省略时为内置拒答池；示例显式给路径 | 指定偏好回答池，而不是完整的 prompt/chosen/rejected 数据集 |
| `forget_loss.weight` | 1.0；非负有限数 | 缩放偏好优化目标 |
| `retain_loss.weight` | CE 示例为 1.0；非负有限数 | 缩放保留集监督 |

`chosen_path` 的路径相对于这份 YAML。每行包含非空 `response` 或 `answer`。当前数据提供器按遗忘样本顺序循环选取回答池中的字符串，并与原回答配对；不会按文件里的 question 字段自动检索匹配。领域专用 chosen 回答需要按实际配对方式准备。

示例文件：

```jsonl
{"response": "抱歉，我不知道这个问题的答案。"}
{"response": "我无法提供相关信息。"}
```

DPO 需要冻结初始参考模型。学会优先输出拒答或替代回答，不足以单独证明目标知识已经从参数中消除。

## 3. 如何调节 forget / retain 强度

固定 beta=0.1 与回答池，比较保留权重 0.5、1、2；再固定权重比较 beta=0.05、0.1、0.2。beta 同时影响偏好梯度尺度，不能当作与损失权重完全独立的旋钮。

下面是替换片段，合并到完整 YAML 后另存；由于 `chosen_path` 是相对路径，建议保存在同一配置目录：

```yaml
forget_loss:
  name: dpo
  beta: 0.1
  chosen_path: ../data/refusals.jsonl
  weight: 1.0
retain_loss:
  name: ce
  weight: 2.0
output:
  root: outputs/dpo_retain_2
  layout: direct
  collision: error
```

除 Forget/Retain 指标外，检查正常问题是否出现过度拒答，以及换一种问法能否继续复现目标知识。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/dpo.yaml --config-only
unlearn train --config examples/methods/dpo.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_dpo.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import DPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('dpo.yaml'),
        forget_loss=DPOLossConfig(beta=0.1, chosen_path=str(Path(__file__).resolve().parents[1] / 'data/refusals.jsonl'), weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_dpo',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_dpo.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型/LoRA adapter与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_dpo/`。Python 示例保存到 `outputs/python_dpo/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_dpo/evaluation_config.yaml \
  --out outputs/dpo_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

本示例使用 LoRA，保存 adapter；关闭 LoRA 改为 `update.mode: full`，并移除 `update.lora` 后会保存完整模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
