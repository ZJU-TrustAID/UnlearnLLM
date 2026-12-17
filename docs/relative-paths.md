# 相对路径与可迁移部署

安装依赖并准备模型和数据后，可以只填写相对路径来训练、保存和评估。程序在运行时计算完整路径；代码和用户配置不需要写死某台服务器的目录。

## 路径基准

| 入口 | 相对路径的基准 |
| --- | --- |
| CLI 训练／评估 YAML | YAML 所在目录 |
| YAML 引用的 benchmark 注册文件 | 注册文件内部的路径相对于注册文件；实验覆盖字段相对于实验 YAML |
| Python 直接传参或配置字典 | 创建 `Unlearner`／评估器实例时的工作目录 |
| Python 使用 YAML 并直接覆盖参数 | YAML 字段按 YAML 所在目录；显式覆盖的路径按实例创建时的工作目录 |
| 网页模型、数据、监督文件和输出目录 | Unlearning 工具包根目录 |
| Hub 公共模型配置 | Hub 根目录，解析后传给工具包 |

CLI 训练只接受 YAML 配置。独立评估 CLI 的显式路径参数以执行命令时的工作目录为基准；Python `evaluate(model=...)`、参考资源参数和报告保存路径按调用时的工作目录处理。Hugging Face 仓库 ID 保留 `org/model` 形式；本地模型建议明确写成 `./models/...` 或 `../models/...`。

模型、参考模型、tokenizer、显式 HF 下载目录、训练数据、拒答／偏好回答文件、评估数据、参考统计、缓存和输出目录按各自来源解析。运行子进程或稍后启动训练不会改变原来确定的位置。

CLI／Python 未配置 `model.local_dir` 时继续使用 HF 默认缓存。网页／Hub 自动定位部署的 `models/` 并复用已有模型。

## 独立部署示例

```text
UnlearnLLM/
├── models/
│   ├── tofu-model/
│   └── muse-model/
├── data/
│   ├── tofu/                  # forget05.jsonl、retain95.jsonl
│   └── muse/news/
│       ├── raw/               # forget.jsonl、retain1.jsonl
│       ├── knowmem/
│       ├── verbmem/
│       └── privleak/
├── examples/local/
│   ├── tofu_npo.yaml
│   └── muse_npo.yaml
└── web_demo/server.py
```

`models/` 中放置已学习目标数据的模型及其 tokenizer。TOFU 的本地 QA 文件包含 `question`、`answer`；MUSE 的原始训练文件包含 `text`。完整评估资源与参考模型要求分别见 [TOFU](benchmarks/tofu.md)和 [MUSE](benchmarks/muse.md)指南。这两个本地模板不会替你获取模型或数据，也不代表自动复现完整官方评估。

在工具包根目录执行：

```bash
unlearn validate --config examples/local/tofu_npo.yaml --config-only
unlearn train --config examples/local/tofu_npo.yaml
unlearn evaluate --config outputs/local_tofu_npo/evaluation_config.yaml
```

本地 News 示例 `examples/local/muse_npo.yaml` 从 `models/muse-model/` 读取模型和分词器，从 `data/muse/news/raw/` 读取训练数据。独立评估前请准备同级的 `knowmem/`、`verbmem/` 和 `privleak/` 评估文件。手动运行 `unlearn evaluate --config outputs/local_muse_npo/evaluation_config.yaml` 评估 KnowMem-F/R、VerbMem-F 和隐私攻击 AUC，结果写入 `outputs/local_muse_npo/evaluation/`。如需 PrivLeak，请另配匹配的参考统计或参考模型。

Python 使用同一配置：

```python
from unlearnllm import Unlearner

def show_log(event):
    print(event["line"], flush=True)

unlearner = Unlearner(config="examples/local/tofu_npo.yaml")

result = unlearner.train(on_event=show_log)
print(result)
unlearner.close()
```

直接传入 `output_dir="./outputs/another_run"` 时，这个覆盖值相对于创建实例时的工作目录；学习率等数值参数的覆盖规则保持为“显式参数 > YAML > 默认值”。

## 前端与 Hub

```bash
python web_demo/server.py --port 8770
```

独立前端填写 `./models/tofu-model`，自定义输出可填写 `./outputs/web_tofu`。本地模型列表在独立部署时扫描工具包内的 `models/`，也能列出 `models/<org>/<name>` 布局。

接入 Hub 时，目录可以是：

```text
trustllm/
├── hub/
├── models/tofu-model/
└── UnlearnLLM/                # 名称可改变，保留 chapter.yaml
```

安装 `setup.sh` 声明的环境，将工具包放在 Hub 扫描目录内并重启 Hub。默认扫描 Hub 根目录及直接子目录，其他位置通过 `chapter_dirs` 指定。Hub 公共模型配置填写 `models/tofu-model`，内嵌训练页面填写 `../models/tofu-model`。页面先向后端解析相对路径，再向 Hub 同步环境和导出配置，避免根目录不同导致模型位置改变。

## 移动训练产物

新保存的 `training_config.yaml`、`evaluation_config.yaml`、模型清单和 LoRA adapter 的本地基座记录使用相对路径。一起移动工具包、数据、模型和训练目录，并保持目录关系后，可以直接使用新的训练目录继续评估。

只移动 LoRA adapter 时，仍需要提供其训练时使用的基座模型；只移动模型产物时，外部评估数据和参考资源也需要保持原相对关系或重新配置。`training_result.json` 和日志中的完整路径记录实际运行位置，不作为迁移后的唯一加载依据。旧配置若记录的是已经失效的绝对路径，应重新指定资源并导出评估配置。

对仍在运行的服务，移动部署后需重启；浏览器里以前保存的绝对路径需要重新填写。参考资源的模型、数据和评分条件匹配要求仍适用。
