# 机器遗忘“实践与应用”配套配置

在 `unlearning_toolkit` 根目录准备环境：

```bash
bash setup.sh
conda activate unlearning-toolkit
```

安装脚本创建或复用环境并补装依赖，不运行训练。网页入口为：

```bash
python web_demo/server.py --host 127.0.0.1 --port 8770
```

## 命令行训练

| 配置 | 方法与更新方式 | 输出目录 |
| --- | --- | --- |
| `train_npo.yaml` | NPO + CE 保留损失，LoRA 更新 | `outputs/book_npo_cli/` |
| `train_rmu.yaml` | RMU + 表征 MSE 保留损失，指定层更新 | `outputs/book_rmu_cli/` |

两份配置均从同一个初始 TOFU 模型出发，使用 `forget05`、`retain95`、自动提示模板，并限制为 20 次优化器更新。它们用于短程运行；完整轮数训练需将 `training.max_steps` 改为 0。RMU 不接续 NPO 的产物。

```bash
unlearn resolve --config docs/book_practice/train_npo.yaml
unlearn validate --config docs/book_practice/train_npo.yaml --config-only
unlearn validate --config docs/book_practice/train_npo.yaml
CUDA_VISIBLE_DEVICES=0 unlearn train --config docs/book_practice/train_npo.yaml

unlearn validate --config docs/book_practice/train_rmu.yaml --config-only
CUDA_VISIBLE_DEVICES=0 unlearn train --config docs/book_practice/train_rmu.yaml
```

GPU 0 仅为示例，按实际可用设备修改。网页 GPU 勾选不自动作用于这些终端命令。`validate --config-only` 不下载数据或加载模型；去掉该选项会检查数据，可能下载数据，但仍不加载模型权重。仅 `train` 执行实际训练。

NPO beta 位于 `method.objective.forget[].params.beta`，保留强度位于 `method.objective.retain[].weight`，LoRA alpha 位于 `update.lora.alpha`，三者不同。RMU 使用 `update.mode: native_local`，指定层与干预尺度位于 `update.rmu`，不使用 LoRA。

`output.layout: direct` 使模型/适配器直接保存到上述目录，不追加 `final/`。已有目录默认拒绝覆盖；新实验应修改 `output.root`，重复相同设置可在 YAML 中设置 `output.collision: retrain` 选择 `_v2` 等新目录。它不会接续旧模型训练。

## 独立评估

`tofu_eval.yaml` 用于正文中的初始模型、NPO 与 RMU 训练产物比较，固定数据划分和 `basic` 协议。训练配置关闭自动评估，可在需要时单独运行 `unlearn evaluate`。评估操作详见上级目录的正文。
