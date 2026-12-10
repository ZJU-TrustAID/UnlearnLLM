# SimNPO：长度归一化、无参考遗忘目标

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

使用平均回答 NLL 和可配置偏移构造遗忘目标；本示例配合 CE 保留。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/simnpo.yaml](../../examples/methods/simnpo.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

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
  name: simnpo
  beta: 0.1
  gamma: 0.0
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
  root: ../../outputs/method_simnpo
  layout: direct
  collision: error
```

## 2. 遗忘目标与核心参数

SimNPO 不需要为遗忘目标加载参考模型。当前实现使用每条回答有效 token 的**平均** NLL：

$$\bar\ell_\theta=\ell_\theta^{sum}/N,\qquad L_f=-\frac{2}{\beta}\mathbb E\log\sigma\!\left[\beta(\bar\ell_\theta-\gamma)\right].$$

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.beta` | 0.1；正有限数 | 控制 sigmoid 随平均 NLL 与 gamma 的差变化的形状，同时参与外部 `2/beta` 缩放 |
| `forget_loss.gamma` | 0.0；任意有限数 | 平均 NLL 空间中的偏移；固定当前 NLL 和 beta 时，提高 gamma 会增加该样本遗忘梯度的幅度 |
| `forget_loss.weight` | 1.0；非负有限数 | 缩放整个 SimNPO 遗忘项 |
| `retain_loss.weight` | CE 示例为 1.0；非负有限数 | 调整保留集监督的相对贡献 |

gamma 与平均 NLL 使用同一尺度，不是“目标遗忘百分比”。归一化减弱了回答长度对损失的直接影响，但不保证不同数据集使用相同 beta/gamma 就得到相同效果。SimNPO 的遗忘项无参考；如果把保留项换为 KL，仍需要 KL 的参考模型。

## 3. 如何调节 forget / retain 强度

先固定 beta=0.1、gamma=0，比较保留权重 0.5、1.0、2.0；再固定权重比较 gamma=0、0.5、1.0。下面是替换片段，需合并、另存完整 YAML：

```yaml
forget_loss:
  name: simnpo
  beta: 0.1
  gamma: 0.5
  weight: 1.0
retain_loss:
  name: ce
  weight: 2.0
output:
  root: outputs/simnpo_gamma05_retain2
  layout: direct
  collision: error
```

这段展示可配置的位置；实际对照实验应分别改变 gamma 或保留权重，不一次改变多项。上述值为教学实验点，不能直接作为不同模型的最优值。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/simnpo.yaml --config-only
unlearn train --config examples/methods/simnpo.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_simnpo.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import SimNPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('simnpo.yaml'),
        forget_loss=SimNPOLossConfig(beta=0.1, gamma=0.0, weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_simnpo',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_simnpo.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型/LoRA adapter与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_simnpo/`。Python 示例保存到 `outputs/python_simnpo/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_simnpo/evaluation_config.yaml \
  --out outputs/simnpo_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

本示例使用 LoRA，保存 adapter；关闭 LoRA 改为 `update.mode: full`，并移除 `update.lora` 后会保存完整模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
