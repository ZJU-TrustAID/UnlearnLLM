# GA：梯度上升遗忘

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

通过增大遗忘目标的交叉熵降低原回答概率，配合保留目标约束其他能力。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/ga.yaml](../../examples/methods/ga.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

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
  name: ga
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
  root: ../../outputs/method_ga
  layout: direct
  collision: error
```

## 2. 遗忘目标与核心参数

在当前实现中，GA 遗忘项是回答目标 token 的负交叉熵：

$$L_f=-\mathrm{CE}_{forget},\qquad L=w_fL_f+w_rL_r.$$

最小化负交叉熵，会降低模型对原遗忘回答的拟合程度。TOFU 中问题前缀不计入回答交叉熵；MUSE 原始文本采用 full-sequence 监督，详见 benchmark 指南。

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.weight` | 1.0；非负有限数 | 缩放负交叉熵遗忘项；固定保留项时，提高它会增加遗忘目标在总梯度中的相对贡献 |
| `retain_loss.weight` | CE 示例为 1.0；非负有限数 | 缩放保留集交叉熵；提高它会加强保留目标的相对约束 |

GA 没有独有的 beta 或温度参数。总损失可以为负，不能据此认定训练失败；也不能仅根据损失持续下降就认定遗忘有效。

## 3. 如何调节 forget / retain 强度

先固定 `forget_loss.weight: 1.0`，把保留权重依次设为 0.5、1.0、2.0。下例是替换片段，需合并到完整 YAML 并另存，输出目录也要区分：

```yaml
retain_loss:
  name: ce
  weight: 2.0
output:
  root: outputs/ga_retain_2
  layout: direct
  collision: error
```

遗忘不足时再单独比较遗忘权重 0.5、1.0、2.0；保留能力明显下降时优先检查遗忘和保留两项的权重、尺度与数据。此处数值是教学对照点，不是通用最优值。两个权重相同不代表梯度影响相同。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/ga.yaml --config-only
unlearn train --config examples/methods/ga.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_ga.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import GALossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('ga.yaml'),
        forget_loss=GALossConfig(weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_ga',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_ga.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型/LoRA adapter与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_ga/`。Python 示例保存到 `outputs/python_ga/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_ga/evaluation_config.yaml \
  --out outputs/ga_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

本示例使用 LoRA，保存 adapter；关闭 LoRA 改为 `update.mode: full`，并移除 `update.lora` 后会保存完整模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
