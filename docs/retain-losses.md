# 保留损失与 forget / retain 强度调节

[返回 README](../README.md) · [通用配置](training-options.md) · [NPO 完整 YAML](../examples/methods/npo.yaml) · [RMU 完整 YAML](../examples/methods/rmu.yaml)

## 1. 总目标与两个权重

普通方法的公开配置包含一个遗忘项和可选保留项：

$$L=w_f L_f+w_r L_r.$$

`forget_loss.weight` 对应 $w_f$，`retain_loss.weight` 对应 $w_r$，默认均为 1.0，接受非负有限数。GA 的 $L_f$ 本身是负交叉熵，因此使用正的权重即可；不要为“梯度上升”再填负权重。

完整训练配置见各方法指南。以下片段替换其中的损失部分，其余模型、数据和训练设置保留：

```yaml
forget_loss:
  name: npo
  beta: 0.1
  weight: 1.0
retain_loss:
  name: kl
  temperature: 1.0
  weight: 2.0
```

这里将保留目标的权重从 1 改为 2，没有修改 NPO beta。固定其他条件时，它提高保留目标对总梯度的相对贡献，但不能保证保留指标一定上升或遗忘指标一定下降。不同损失的归约方式、数值尺度和梯度尺度不同，权重相同不代表影响相同。

同时放大两个权重会改变总梯度尺度；即使权重比例相同，受优化器、梯度裁剪等因素影响，也不应当作完全相同的训练。

## 2. CE：保留数据的回答监督

```yaml
retain_loss:
  name: ce
  weight: 1.0
```

CE 在保留数据的有效监督 token 上最小化交叉熵，使模型继续拟合保留回答。TOFU 默认是 completion 监督，MUSE 原始文本是 full-sequence 监督。CE 不需要保留参考模型，但遗忘方法本身仍可能需要参考，例如 NPO/DPO。

Python 对应 `CELossConfig(weight=1.0)`。权重默认 1.0，范围为非负有限数。

## 3. KL：匹配初始参考的预测分布

```yaml
retain_loss:
  name: kl
  temperature: 1.0
  weight: 1.0
```

令 $p^T=\mathrm{softmax}(z/T)$，当前实现为：

$$L_r=T^2\,D_{KL}(p_{ref}^T\Vert p_\theta^T).$$

| 字段 | 默认值与范围 | 含义 |
| --- | --- | --- |
| `retain_loss.temperature` | 1.0；正有限数 | 同时缩放学生和参考 logits；较高温度使分布更平缓，并让非最高概率类别的关系更可见 |
| `retain_loss.weight` | 1.0；非负有限数 | 缩放经过 `T²` 补偿后的 KL 项 |

代码在有效监督位置上计算 `KL(reference || student)`，并使用温度平方补偿。温度同时改变分布形状与梯度，不应直接解释成“更大的保留强度”。建议先固定 T=1 调权重，再固定权重比较不同 T，并记录实际分数和回答。

Python 对应 `KLLossConfig(temperature=1.0, weight=1.0)`。即使 GA/SimNPO/ME/IDK 的遗忘项不需要参考，选择 KL 后也会需要保留参考。默认参考为训练初始模型；它与 Forget Quality / PrivLeak 的 retain-only 评估参考是两种用途。

## 4. 禁用保留项与权重为零

YAML 显式禁用：

```yaml
retain_loss: null
```

Python 使用 `retain_loss=None`，字符串 `none` 也兼容。**省略字段沿用配置或方法默认值，显式 null/None 则关闭**；二者不能混淆。

| 配置 | 是否计入总目标 | 数据和参考处理 |
| --- | --- | --- |
| `retain_loss.weight: 0` | 该保留项贡献为 0 | 项仍存在，仍可能准备 retain 数据、计算信号和加载参考 |
| `retain_loss: null` | 删除保留项 | 默认数据模块跳过 retain 数据，也不再为这项准备参考 |

NPO/DPO 的遗忘项仍需要参考，不因关闭保留项而消失。所有权重都为零不构成有意义的优化目标。

## 5. RMU 的固定 MSE

RMU 的完整配置中省略 `retain_loss`：

```yaml
forget_loss:
  name: rmu
  layers: [5, 6, 7]
  steering_coeff: 1.0
  weight: 1.0
  retain_weight: 2.0
update:
  mode: native_local
```

此处 `weight` 缩放遗忘 MSE，`retain_weight` 缩放内部补充的保留表征 MSE。两项在最后一个所选 block 的输出计算，attention mask 排除 padding。`steering_coeff` 调整遗忘目标向量的范数，不是第三个损失权重。具体模块、观测层和控制向量见 [RMU 指南](methods/rmu.md)。

RMU 不接受独立的 CE、KL 或 MSE 保留对象；CLI/Python 可以显式 `retain_loss: null` 禁用固定保留项，网页固定显示 MSE，不提供禁用选择。

Python 对应：

```python
from unlearning_toolkit.losses import RMULossConfig

forget_loss = RMULossConfig(
    layers=[5, 6, 7],
    steering_coeff=1.0,
    weight=1.0,
    retain_weight=2.0,
)
```

## 6. 顶层覆盖与字段优先级

推荐普通方法使用 `retain_loss.weight`，RMU 使用 `forget_loss.retain_weight`，避免在一份配置重复设置同一项。

兼容接口也接受顶层 `retain_weight`，它**替换**最终单个保留项的权重，不与原权重相乘。例如普通方法中 `retain_loss.weight: 1` 再设置顶层 `retain_weight: 2`，最终为 2；RMU 顶层值会覆盖 `forget_loss.retain_weight`。保留项已被 null 禁用时，权重覆盖不会把它重新启用。

Python 显式参数优先于 YAML，再补默认值。传入 loss 对象会整体替换相应损失组；例如用默认 `KLLossConfig()` 覆盖 YAML 时，温度和权重均来自新对象的默认值，不只替换名称。[通用训练配置](training-options.md)提供完整说明。

## 7. 一次可复核的权衡实验

1. 固定初始模型、forget/retain 划分、训练预算、seed 和评估设置。
2. 固定遗忘权重 1.0、方法内部参数不变，只将保留权重设为 0.5、1.0、2.0。
3. 每组另存完整 YAML，使用不同 `output.root`，并从同一初始模型重新开始训练。
4. 使用每组自动生成的 `evaluation_config.yaml`，选择相同指标与参考条件。
5. TOFU 同时检查 Forget 和 Model Utility / 保留组；MUSE 同时检查 KnowMem-F/R、VerbMem-F 与隐私指标；抽查原回答与生成结果。
6. 根据结果再单独调整遗忘权重或方法内部参数，不把同时变化的多项因素归为某一个参数的作用。

上述数值是教学对照点，不是预先验证的最佳参数。可先做小规模流程验证，但应标明样本子集；最终效果判断依靠独立评估，而非训练损失或出现拒答措辞。
