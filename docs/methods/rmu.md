# RMU：表征干预与局部参数更新

[返回 README](../../README.md) · [通用训练配置](../training-options.md) · [保留损失与强度调节](../retain-losses.md)

通过固定控制向量改变遗忘输入的内部表征，并约束保留输入的表征变化。

## 1. 完整 YAML 与前置条件

以下配置可以直接交给训练 CLI。先完成 `bash setup.sh` 并激活 `unlearning-toolkit`，以下命令均在工具包根目录执行。模型需已经学过目标知识；本例使用 TOFU 完整数据微调模型与 Forget 5% / Retain 95% 划分。模型/tokenizer 的下载授权、数据和评估说明见 [TOFU 指南](../benchmarks/tofu.md)。`gpus: []` 继承启动进程可见设备，可在 YAML 中改为实际可用的物理卡。

配置文件：[examples/methods/rmu.yaml](../../examples/methods/rmu.yaml)。学习率等是本教学配置显式设置，不代表通用最佳训练参数。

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
  name: rmu
  layers:
  - 5
  - 6
  - 7
  steering_coeff: 1.0
  weight: 1.0
  retain_weight: 1.0
learning_rate: 2.0e-05
epochs: 1
batch_size: 1
gradient_accumulation_steps: 1
max_length: 512
seed: 42
gpus: []
update:
  mode: native_local
training:
  mixed_precision: bf16
evaluation: false
output:
  root: ../../outputs/method_rmu
  layout: direct
  collision: error
```

## 2. 表征干预与核心参数

本实现冻结大部分模型参数，仅更新所选 block 的 `mlp.down_proj` 参数。**表征损失在最后一个所选 block 的输出计算**，而不是分别对列表中的每一层计算后求和。令该层为 $k$，$u$ 为由 seed 固定的一条随机单位向量：

$$L=w_f\,\mathrm{MSE}(h_\theta^k(D_f),c u)+\alpha\,\mathrm{MSE}(h_\theta^k(D_r),h_{ref}^k(D_r)).$$

两项使用 attention mask 排除 padding；TOFU 的 RMU 表征约束覆盖非 padding 输入位置，不能与只在回答 token 上计算的 CE 直接比较数值尺度。保留参考来自初始模型。

| YAML 字段 | 默认值与范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `forget_loss.layers` | `[5, 6, 7]`；非空、递增、唯一的非负整数，必须小于模型层数 | 决定可更新的 block；列表最大层号还决定表征观测位置 |
| `forget_loss.steering_coeff` | 1.0；非负有限数 | 公式中的 c，控制单位控制向量的目标范数，不是损失权重 |
| `forget_loss.weight` | 1.0；非负有限数 | 公式中的 w_f，缩放遗忘侧 MSE |
| `forget_loss.retain_weight` | 1.0；非负有限数 | 公式中的 alpha，缩放固定的保留侧表征 MSE |

层号从 0 开始；当前更新掩码要求模型具有 `.layers.<n>.mlp.down_proj` 结构。增加层数还可能改变观测位置，不应直接解释为“遗忘更强”。`steering_coeff: 0` 把目标设为零向量，仍执行遗忘 MSE，不等于关闭遗忘项。seed 改变控制方向，做参数对照时应固定。

完整 YAML **不填写 `retain_loss`**，由 RMU 补充固定 MSE。它不接受独立的 CE、KL 或 MSE 对象，也不支持 `update.mode: lora/full`。本配置显式使用 `native_local`。

## 3. 如何调节 forget / retain 强度

先固定 layers、steering_coeff 和遗忘权重，比较 retain_weight=0.5、1、2。下面是替换片段，合并到完整 YAML 后另存：

```yaml
forget_loss:
  name: rmu
  layers: [5, 6, 7]
  steering_coeff: 1.0
  weight: 1.0
  retain_weight: 2.0
output:
  root: outputs/rmu_retain_2
  layout: direct
  collision: error
```

再固定权重比较 steering_coeff=0.5、1、2。需要改变层位置时另开一组实验，记录最后观测层。以上是教学对照点，不是跨模型通用最优值。先比较保留能力与目标记忆，再决定是否调整干预目标或遗忘权重。

CLI/Python 可使用 `retain_loss: null` / `None` 取消固定保留项，此时跳过 retain 数据和对应 MSE 参考；网页固定显示 MSE，不提供禁用选项。`retain_weight: 0` 仍保留并计算该项，与删除保留项的资源行为不同。

## 4. 检查配置并训练

```bash
unlearn validate --config examples/methods/rmu.yaml --config-only
unlearn train --config examples/methods/rmu.yaml
```

`--config-only` 不加载模型或下载训练数据，不能证明远端资源可访问或显存足够。训练参数只从 YAML 读取，不使用 CLI 学习率覆盖。比较参数时另存同目录 YAML 并修改 `output.root`，已有输出默认拒绝覆盖。

## 5. 等价 Python 配置

下面直接实例化 loss 对象，公共模型/数据/训练设置复用同一份 YAML。显式对象整体覆盖对应 YAML 损失组；Python 使用独立输出目录。无需给脚本传运行参数：

```python
"""Run from the toolkit root: python examples/methods/train_rmu.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import RMULossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('rmu.yaml'),
        forget_loss=RMULossConfig(layers=[5, 6, 7], steering_coeff=1.0, weight=1.0, retain_weight=1.0),
        output_dir='outputs/python_rmu',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
```

```bash
python examples/methods/train_rmu.py
```

## 6. 产物、评估和比较

CLI 配置使用 direct 布局，模型完整权重与 `training_config.yaml`、`training_result.json`、`evaluation_config.yaml` 保存到 `outputs/method_rmu/`。Python 示例保存到 `outputs/python_rmu/`；终端显示实际产物路径。成功保存不等于遗忘有效。

```bash
unlearn evaluate --config outputs/method_rmu/evaluation_config.yaml \
  --out outputs/rmu_evaluation.json
```

TOFU 同时查看 Forget 与 Retain / Real Authors / World Facts 的表现，并检查逐样本回答。需要 Forget Quality 时另提供匹配的 retain-only 参考，不能用训练初始参考代替。MUSE 则结合 KnowMem、VerbMem 和隐私指标；原始文本流程支持 GA/NPO/SimNPO/ME/RMU，DPO/IDK 需要问答目标，不能直接套用。

训练可见设备不等于评估设备配置；评估当前为单设备加载，可在评估命令加 `--device cuda:0` 或先设置进程可见卡。更多步骤见 [TOFU](../benchmarks/tofu.md)、[MUSE](../benchmarks/muse.md)及[评估选项](../evaluation-options.md)。

## 7. 使用边界

RMU 不使用 LoRA，保存完整模型；所选层结构和层号需要适配模型。遗忘与保留损失尺度可能不同，单看损失大小或同名超参数不足以比较方法；固定模型、数据、监督 mask、训练预算与评估协议再做对照。[保留损失指南](../retain-losses.md)说明权重为零、禁用保留项、参考依赖和顶层覆盖的区别。
