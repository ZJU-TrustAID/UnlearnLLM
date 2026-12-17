# 通用训练配置与运行方式

[返回 README](../README.md) · [保留损失](retain-losses.md) · [TOFU](benchmarks/tofu.md) · [MUSE](benchmarks/muse.md)

本页解释模型、数据、运行参数和产物。算法相关的 beta、gamma、层号、控制向量及 forget/retain 权重在各方法指南中逐项讲解。

## 1. 环境与完整配置入口

在工具包根目录运行：

```bash
bash setup.sh
conda activate unlearnllm
```

默认脚本创建或复用 Python 3.11 环境，安装训练依赖、ROUGE 与 SciPy 等评估依赖，并检查 PyTorch CUDA。脚本不启动训练或下载模型权重。已有环境可重跑补装，无须删除重建。

七份完整方法配置位于 `examples/methods/`。以 NPO 为例：

```bash
unlearn resolve --config examples/methods/npo.yaml
unlearn validate --config examples/methods/npo.yaml --config-only
unlearn train --config examples/methods/npo.yaml
```

`resolve` 展开配置；`validate --config-only` 不下载数据、不加载权重，但会检查明确引用的拒答/偏好回答文件等配置输入。去掉 `--config-only` 会进一步检查并按需获取训练数据。预检通过不等于模型结构、下载权限、显存或训练效果已经验证。

训练 CLI **只读取 YAML**，不支持通过 `--model`、`--learning-rate` 等命令行参数覆盖训练设置。独立评估 CLI 支持设备、模型、指标等覆盖参数，其规则与训练入口不同。

## 2. 公共字段与 YAML 位置

| YAML 字段 | 当前默认 / 示例 | 含义 |
| --- | --- | --- |
| `model.source`、`model.name_or_path` | 示例为 HF ID | 本地模型或 Hugging Face 仓库；需已学习过目标遗忘数据 |
| `model.dtype` | 示例显式 `bfloat16` | 模型权重加载精度；CPU 可显式用 float32 |
| `model.device_map` | 示例显式 `auto` | Transformers/Accelerate 自动分配模型层 |
| `benchmark` | TOFU 或 MUSE 配置 | 数据来源、划分、监督方式与评估任务 |
| `learning_rate` | 解析默认 `1e-5`；教学 YAML 显式 `2e-5` | 优化器学习率 |
| `epochs` | 默认 1 | 可为正小数；执行对应训练预算 |
| `batch_size` | 运行默认 1 | 每个微批次的样本数 |
| `gradient_accumulation_steps` | 运行默认 1 | 若干微批次后更新参数 |
| `max_length` | 运行默认 512 | 训练序列最大长度，至少 2；不是生成回答长度 |
| `max_steps` | 默认 0 | 0 按轮数执行，正数限定更新步数 |
| `seed` | 默认 42 | 数据顺序与随机性；RMU 控制向量也受其影响 |
| `lr_scheduler_type` | 默认 `constant` | 可选 constant、linear、cosine |
| `warmup_ratio` / `warmup_steps` | 默认 0 | 学习率预热设置 |
| `gpus` | 示例显式 `[]` | 非空时指定物理可见设备；空列表继承启动进程设置 |
| `training.mixed_precision` | 示例显式 `bf16` | 训练计算的混合精度，与权重加载精度分别配置 |
| `evaluation: false` | 仅训练示例 | 不自动执行训练后评估；成功保存后仍生成评估 YAML |

解析器和运行器默认值与教学示例值分开记录，不把示例学习率或 LoRA dropout 当作框架默认值。所有方法都需要按模型、数据和显存调整运行参数。

## 3. 模型来源、缓存与路径

CLI/Python 使用本地路径或 HF 默认缓存；显式 `model.local_dir` 才请求指定下载目录，`cache_dir` 可改变缓存根目录。网页/Hub 保留共享模型目录和旧目录复用机制。

本地模型和数据路径以 YAML 所在目录为基准。例如配置位于 `examples/methods/` 时，`chosen_path: ../data/refusals.jsonl` 指向 `examples/data/refusals.jsonl`。HF ID 不按本地路径处理。输出目录同样相对于 YAML 所在目录；Python 显式覆盖的路径按实例创建时的工作目录解析。完整规则与迁移示例见[相对路径指南](relative-paths.md)。

```yaml
model:
  source: local
  name_or_path: ../../models/my-tofu-model
  dtype: bfloat16
  device_map: auto
```

上例是替换模型段的片段。自行选择本地 checkpoint 时，应确认其训练来源、tokenizer 和原始提示模板；仅目录名相似不能证明已经学过目标数据。

## 4. 可见设备与更新方式

```yaml
gpus: [4, 5]
model:
  source: huggingface
  name_or_path: locuslab/tofu_ft_llama2-7b
  dtype: bfloat16
  device_map: auto
```

4、5 为示例物理卡号。设置多个可见设备不代表启动 DDP；模型使用自动层分配，不能保证平均占用每张卡。当前训练要求权重驻留 GPU（或完全驻留 CPU），不支持训练期间 CPU/GPU 混合或磁盘卸载。参考模型可能增加显存需求，普通 LoRA 也不等于不需要参考。

普通方法可以选择：

```yaml
update:
  mode: lora
  lora:
    rank: 16
    alpha: 32
    dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj]
```

- `rank` 控制低秩矩阵维度，`alpha` 控制适配器缩放，`dropout` 控制适配器 dropout。它们属于更新方式设置，不是 NPO beta 或 RMU 保留权重。
- 当前 LoRA 默认 rank=16、alpha=32、dropout=0.0；教学配置显式将 dropout 设为 0.05。
- 全量训练使用 `update: {mode: full}`，移除 LoRA 段。
- RMU 仅使用 `update: {mode: native_local}`，具体模块与层号见 [RMU](methods/rmu.md)。

## 5. Python 配置及优先级

`Config(yaml_path=...)` 读取 YAML 后逐层合并字典。只修改指定的键，列表和标量整体替换，显式的 `0`、`False`、`None` 和空列表都会保留。修改仅在内存中生效。YAML 中的相对路径以 YAML 文件所在目录为基准，Python 传入的路径以创建 `Config` 时的工作目录为基准。用 `config.to_dict()` 查看合并后的副本，创建训练器时再校验并补全默认值。

以下示例读取 [NPO 配置](../examples/methods/npo.yaml)，调整遗忘强度与保留权重。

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

示例通过 `training` 覆盖 YAML 中的学习率和训练轮数，并保留 `mixed_precision`。同一参数只需写在一处。

显式 Python 参数 > YAML > 方法默认值。直接传给 `Unlearner` 的 loss 对象整体替换对应组；对象未填写的字段采用对象默认值。省略 `retain_loss` 会继承，显式 `None` 会关闭。0、False 等显式值不因真假判断被忽略。顶层 `retain_weight` 是最终保留权重覆盖，不与嵌套值相乘。

各方法均有独立 `examples/methods/train_<method>.py`，直接修改代码后运行，不传 `--task`。可用 `unlearner.config` 查看生效配置，用 `save_config(path)` 保存；训练开始前仍应核对输出目录和模型资源。

## 6. 模型产物与评估 YAML

新方法示例均使用：

```yaml
output:
  root: outputs/my_experiment
  layout: direct
  collision: error
```

direct 布局的模型文件和训练配置直接保存在 `output.root`。LoRA 保存 adapter 与 tokenizer，full/RMU 保存完整模型。其他旧配置可能使用带运行名或 `final/` 的布局，实际模型路径以终端和 `training_result.json` 为准。

训练目录还保存 `training_config.yaml`、`training_result.json`、状态及相关记录；成功保存模型后生成 `evaluation_config.yaml`。Python 的 `TrainingResult` 提供 `model_path`、`config_path` 和 `log_path`；当前 Python 完整日志可能位于临时训练任务目录，按实际返回路径查看。

```bash
unlearn evaluate --config outputs/my_experiment/evaluation_config.yaml
```

训练仅生成评估配置，即使旧 YAML 指定 `after_training: true` 也不会执行评估。需要时请单独运行 `unlearn evaluate`。评估指标、参考条件和显存按 [TOFU](benchmarks/tofu.md)、[MUSE](benchmarks/muse.md)说明处理；评估当前单设备加载，不继承网页训练多卡选择。

已有旧结果可补生成：

```bash
unlearn eval-config --from-output outputs/my_experiment
```

输出冲突默认报错。重复实验可以改目录，或在 YAML 中用 `collision: retrain` 选择新后缀目录；`overwrite` 会删除旧产物，需明确使用。训练 CLI 不接受 `--overwrite`，评估 CLI 的同名参数只影响评估结果。

## 7. 训练工作台

```bash
python web_demo/server.py --port 8770
```

访问 `http://127.0.0.1:8770`，可使用 `--host`、`--port`。网页配置模型、数据、方法和训练参数，只在点击开始后执行真实训练；没有预设训练回放。运行中可停止，刷新只恢复表单并查询任务，不重新提交训练。

网页当前只提供训练。普通方法可选 CE、KL 或禁用；RMU 固定 MSE、禁用 LoRA，保留强度可调。独立评估通过 CLI/Python 运行。完整说明见 [独立 Demo](../web_demo/README.md)。
