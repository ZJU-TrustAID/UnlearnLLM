# NPO：相对初始参考的遗忘

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

通过当前模型与冻结初始参考在遗忘回答上的似然差调整遗忘学习。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/npo.yaml](../../examples/methods/npo.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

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
  root: ../../outputs/method_npo
  layout: direct
  collision: error
```

## 2. 遗忘目标与核心参数

记 $\ell_\theta^{sum}$ 为当前模型在一条遗忘回答的有效 token 上的 NLL 总和，$\ell_{ref}^{sum}$ 为冻结参考模型的对应值。当前实现为：

$$L_f=-\frac{2}{\beta}\mathbb E\log\sigma\!\left[\beta(\ell_\theta^{sum}-\ell_{ref}^{sum})\right].$$

参考模型默认来自训练开始时的初始模型，不是 TOFU Forget Quality 使用的 retain-only 重训练参考。当前实现使用回答 NLL 的**总和**，不能直接套用 SimNPO 的平均 NLL 解释。

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.beta` | 0.1；正有限数 | 缩放 sigmoid 中的当前/参考 NLL 差，并出现在外部 `2/beta` 缩放中，改变样本梯度随差值衰减的形状 |
| `forget_loss.weight` | 1.0；非负有限数 | 缩放整个 NPO 遗忘目标 |
| `retain_loss.weight` | 1.0；非负有限数 | 缩放本示例的 KL 保留目标 |
| `retain_loss.temperature` | 1.0；正有限数 | KL 分布软化温度；实现同时乘以温度平方，详见保留损失指南 |

当 NLL 差已为正时，较大的 beta 会使对应样本的遗忘梯度更快衰减；差为负时影响不同。由于外部缩放，在差为零的位置，对 NLL 差的导数不随 beta 改变。因此 beta 不能直接解释为“越大越强的遗忘权重”。回答长度、mask 和参考模型改变时，差值尺度也会变化。

## 3. 如何调节 forget / retain 强度

先固定 beta=0.1、温度=1.0、遗忘权重=1.0，比较保留权重 0.5、1.0、2.0。下面是替换片段；合并到完整配置后另存，并修改输出目录：

```yaml
retain_loss:
  name: kl
  temperature: 1.0
  weight: 2.0
output:
  root: outputs/npo_retain_2
  layout: direct
  collision: error
```

再固定权重比较 beta=0.05、0.1、0.2，观察相同训练预算下遗忘集与保留集指标。教学对照点不表示最优参数；beta 改变梯度形状，不能通过只看训练损失选择。需要更换保留目标时可把 KL 换为 CE，或用 `retain_loss: null` 禁用。NPO 本身仍需要初始参考模型。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/npo.yaml --config-only
unlearn train --config examples/methods/npo.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_npo.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import NPOLossConfig, KLLossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('npo.yaml'),
        forget_loss=NPOLossConfig(beta=0.1, weight=1.0),
        retain_loss=KLLossConfig(temperature=1.0, weight=1.0),
        output_dir='outputs/python_npo',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_npo.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型/LoRA adapter与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_npo/`。Python 示例保存到 `outputs/python_npo/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_npo/evaluation_config.yaml \
  --out outputs/npo_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

本示例使用 LoRA，保存 adapter；关闭 LoRA 改为 `update.mode: full`，并移除 `update.lora` 后会保存完整模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
