# 实现与历史说明

本页保存重写前的 README，供查阅底层配置、历史实验和旧入口。当前使用方式以[仓库首页](../README.md)、[方法指南](methods/npo.md)和[benchmark 指南](benchmarks/tofu.md)为准；历史环境名称、网页选项和旧评估范围不代表当前默认行为。

# Unlearning Toolkit

环境配置、YAML 命令行、loss 对象/Python 调用和独立网页见 [四部分使用指南](usage.md)。

TOFU／MUSE 的完整协议、参考模型自动评估与缓存、CLI／Python 调用及资源准备，见 [独立评估指南](evaluation.md)。

通过 YAML 选择 benchmark、遗忘方法和超参数，执行数据准备、训练、模型保存与独立评估。

当前提供真实的 Hugging Face/PyTorch 训练引擎。TOFU 和 MUSE 的评估已接入；WMDP 的已有入口暂未完成本轮修复和验证。`resolve` 只解析配置；`validate` 检查数据；`train` 实际训练。

## TrustLLM Hub 接入

在 TrustLLM 集成仓库中，本工具包对应 5-1「机器遗忘」，位于安全对齐之后、5-2「安全护栏」之前。新导出的 Hub YAML 使用 `chapter: "5-1"`，后端兼容此前导出的 `chapter: "4-1"`。Hub 训练工作台支持 TOFU 和 MUSE：TOFU 可选 GA、NPO、SimNPO、ME、DPO、IDK 和 RMU，MUSE 原始文本可选 GA、NPO、SimNPO、ME 和 RMU，默认只训练并保存模型；独立 CLI 保留更多实验配置。已有 Conda 和 NVIDIA 驱动时，在本目录执行 `bash setup.sh`，脚本会创建或复用 `unlearnllm` 环境，安装训练和 TOFU 评估依赖，并检查 PyTorch 是否可见 CUDA。Hub 前端入口为 `/proxy/unlearning/`，同一服务内的指南为 `/proxy/unlearning/guide/`。

## 训练工作台配置

训练页沿用 alignment 的布局：环境配置 → 训练方法与数据 / 通用参数与方法参数 → 输出目录 → 执行控制 → 日志与结果。网页只提供训练，独立 CLI 和显式启用评估的旧 YAML 仍可使用评估能力。

- 环境配置默认选择本地 checkpoint。嵌入 Hub 时继承总览中的本地模型路径和 seed；总览为 HF/API 时保持本地来源，等待选择路径，与 alignment 一致，也可手动切换 Hugging Face ID。之后在本页修改并回传给 Hub。独立启动记忆上次配置。环境面板可折叠，本地模型可从列表选择或手动输入。
- 章内表单是唯一配置与训练入口，Hub 不再显示重复的章节参数抽屉和执行按钮。“生成 YAML”即时请求当前表单快照，只读展示并支持下载；无效表单或未加载的训练页不会回退到缓存配置。
- 网页与 Hub 适配器共用 `training_config.py`。轮数、批量、学习率、最大步数、梯度累积、最大序列长度、scheduler、warmup、LoRA 参数、数据切分和输出目录均参与回传与配置生成。
- 环境配置与 alignment 一致，使用可见 GPU 勾选卡片；不勾选时继承服务的 `CUDA_VISIBLE_DEVICES`，勾选时传给独立 worker。模型加载使用 `device_map="auto"`，由 Transformers/Accelerate 在可见设备上分配层，不再挑选单张空闲卡或调用 `.to()` 把已分配模型收回单卡。精度默认 BF16；CPU CLI 实验可显式指定 float32。自动分配不保证平均使用所有卡；训练不支持 CPU/GPU 混合或磁盘卸载，显存不足时需选择更多 GPU 或更小模型。
- 通用参数与 alignment 对齐：默认轮数 1、批大小 1、学习率 2e-5、最大长度 512、梯度累积 1，支持小数轮数。最大步数、scheduler 和 warmup 收入“高级参数”；默认最大步数 0，执行完整轮数。
- 默认输出目录为 `<当前模型路径>/unlearn/<method>`（如 `/models/tofu/unlearn/npo`），随模型和方法自动更新。手动填写后固定使用自定义路径，可点“恢复默认”。模型文件、配置和指标直接写入该目录，不追加任务编号、运行名或 `final/`。Hub 导出与网页训练共用此规则；已有目录时拒绝覆盖。HF 模型 ID 的默认输出基准为集成仓库的 `models/<org>/<model>`（独立使用时为工具包内的 `models/`）。
- 页面静态资源禁用缓存。更新正在运行的服务时，需重启 unlearning 服务；修改 `chapter.yaml` 后还需重启 Hub 以重新读取清单。

“通用参数”内提供“启用 LoRA”开关，默认开启；关闭后使用全量更新。RMU 的开关未勾选且置灰，固定使用指定层更新。切回其他方法时恢复此前的 LoRA 选择。开关与参数同步到训练请求和 Hub YAML，关闭时不提交 LoRA 参数。LoRA 训练保存 adapter；全量更新和 RMU 保存完整模型。

### TOFU 提示格式自动适配

训练页与 Hub 默认生成 `benchmark.options.prompt_template: auto`。训练和 QA 评估共用 tokenizer 感知的处理：优先使用模型自带 `chat_template`，自动生成用户/助手边界并保留助手结束标记，不重复添加 BOS/EOS；支持 thinking 开关的模板使用 `enable_thinking=False`，与 TOFU 的直接回答数据一致。没有 chat template 时，已知 `tofu_ft_llama2` checkpoint 使用 `[INST]`，其余模型回退 `Question: …\nAnswer: `。

DPO 的 chosen/rejected 和 IDK 拒答采用同一格式，问题与角色前缀不计入回答损失。选用的 fallback 会保存到 tokenizer 配置，重载训练产物时沿用。手写 CLI 配置中的显式 `prompt_template` 继续优先生效；MUSE 原始文本训练不使用聊天模板。

自动适配依据 tokenizer 中记录的格式，无法推断未记录的自定义微调格式；这种 checkpoint 应显式配置模板。模型仍需学过对应 TOFU 数据，LoRA/RMU 的结构兼容要求不变。

运行日志实时显示初始化、数据加载、模型加载、批次准备和保存阶段。耗时阶段每 10 秒报告已用时间（无总量时不显示虚假百分比）；训练阶段使用与 alignment 一致的 tqdm 进度条，显示百分比、当前步/总步、耗时、剩余时间、速度。下载/分片加载进度与训练进度原位刷新，完整日志保存在任务目录的 `train.log`。

### 训练方法

| 方法 | 网页参数 | 更新方式 |
| --- | --- | --- |
| NPO（默认） | beta，默认 0.1 | LoRA / 全量，使用初始模型参考 |
| GA | 通用训练参数 | LoRA / 全量，遗忘集梯度上升 |
| SimNPO | beta=0.1、gamma=0 | LoRA / 全量，无参考模型 |
| ME | 通用训练参数 | LoRA / 全量，最大化遗忘回答的预测熵 |
| DPO | beta=0.1、chosen JSONL 路径 | LoRA / 全量，偏好回答优于遗忘集原回答 |
| IDK | refusal JSONL 路径 | LoRA / 全量，用拒答替换遗忘集回答 |
| RMU | layers=5,6,7、steering_coeff=1、alpha=1 | 指定层原生更新，不使用 LoRA |

遗忘方法和保留损失分别配置：前六种方法默认 CE（交叉熵），也可选择 KL；KL 使用初始模型作为参考、温度为 1。RMU 的保留损失默认固定为初始模型表征的 MSE，也可选择禁用保留项；不能改选 CE/KL。切出 RMU 后恢复此前的 CE/KL 选择。网页与 Hub YAML 使用 `retain_loss` 传递该选择，RMU 强制使用 `activation_mse`。切换方法时仅提交当前方法所需参数，隐藏字段仍保留输入，方便切回；方法选择和参数会记忆到下次打开。Hub 的方法枚举、参数和执行报告同步使用所选方法。

DPO/IDK 路径留空时使用 `configs/data/idk_refusals.jsonl`。自定义文件须为 JSONL，每行包含非空 `response` 或 `answer` 字符串。相对路径以工具包目录为基准；校验和启动均检查数据文件。此文件是拒答/偏好回答池，不是完整训练数据集。

所有方法共用 `retain_weight`（保留强度 · Alpha）：总损失 = 遗忘损失 + Alpha × 保留损失。默认 1，允许非负有限数；0 表示保留项权重为零。CE、KL、RMU 的表征 MSE 都通过 `method.objective.retain[0].weight` 加权。RMU 固定损失类型，但强度可调；旧 `rmu_alpha` 配置仍兼容，新字段优先。它与 LoRA alpha、NPO/DPO beta 及 RMU steering_coeff 独立。

RMU 层号从 0 开始，需按升序填写且不重复；小模型须调整默认 `5,6,7`，使最大层号小于模型层数。当前原生更新针对所选层的 `mlp.down_proj`，适用于兼容的 Llama 类模型结构；保存完整模型。该方法使用冻结参考模型副本，显存需求与 LoRA 方法不同。

## 环境

已有环境可直接复用：

```bash
conda activate un
cd /path/to/TrustLLM-Dev/UnlearnLLM
python -m pip install -e '.[model,train,eval,test]'
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

新环境：

```bash
conda create -n unlearning python=3.11 -y
conda activate unlearning
cd /path/to/UnlearnLLM
# 根据 NVIDIA 驱动安装对应的 PyTorch/CUDA 包。
python -m pip install -e '.[model,train,eval,test]' 'transformers==4.57.1'
python -m pip check
```

本次验证环境为 Python 环境 `un`、torch 2.5.1、Transformers 4.57.1、PEFT 0.17.1、datasets 4.2.0。项目依赖范围不等于所有版本组合均已验证。现有 `un` 环境的 `pip check` 会报告已有 decord 的平台兼容问题；该包不是本 toolkit 的依赖。

仅配置解析可安装 `pip install -e .`；训练需要 `model,train`，评估需要 `eval`。下载 Hub 模型和数据需要网络及相应访问权限。

## 一份配置执行训练与评估

已有示例：

- `configs/experiments/tofu_npo.yaml`
- `configs/experiments/tofu_dpo.yaml`
- `configs/experiments/tofu_idk.yaml`
- `configs/experiments/muse_npo.yaml` 使用官方 MUSE News 模型、独立 Llama-2 分词器和公开数据，训练完成后可手动执行评估。纯本地配置见 `examples/local/muse_npo.yaml`。

```bash
unlearn resolve --config configs/experiments/tofu_npo.yaml
unlearn validate --config configs/experiments/tofu_npo.yaml
CUDA_VISIBLE_DEVICES=0 unlearn train --config configs/experiments/tofu_npo.yaml
```

未安装命令行入口时，使用 `python -m unlearnllm.cli` 替代 `unlearn`。

`validate` 会加载/下载配置需要的数据，检查空数据、DPO/IDK 拒答文件、方法与数据是否兼容及评估前置条件，不加载模型。只检查配置与 evaluator 参数可加 `--config-only`。默认训练引擎在创建输出目录、加载模型前执行同样的预检。

网页／Hub 训练获取的 HF 模型默认下载到集成仓库根目录的 `models/<组织>/<模型>/`，独立使用时为本工具包的 `models/`，然后从该目录加载。非 `main` revision 使用 `revision-<名称>-<哈希>/` 子目录，与 alignment 共用命名规则；网页默认训练输出位于该模型目录的 `unlearn/<method>/`。普通命令行配置继续使用 Hugging Face 默认缓存；只有显式设置 `model.local_dir` 时才下载到指定目录，网页／Hub 生成的配置会带上这个字段。保存的 adapter 清单记录该下载目录，重载时继续复用。配置预览和校验不下载权重；数据集仍使用原有缓存设置。

启动训练时优先检查标准下载目录 `models/<组织>/<模型>/`；默认（`main`）版本在该目录缺失或不完整时，再检查旧目录 `models/<模型名>/`。配置、tokenizer 和权重文件齐全（分片权重须覆盖索引列出的全部文件）就直接本地加载，不调用 HF 下载接口、不检查远程更新。两处都没有完整副本时，仍下载或补全到标准目录，不向旧目录下载。显式指定非 `main` revision 或自定义下载目录时，不回退到旧目录。此检查验证文件存在、非空及 JSON/分片清单结构，不校验权重内容或模型身份；配置预览、训练输出路径和普通 CLI 缓存规则保持不变。

```yaml
version: 1
model:
  source: huggingface
  name_or_path: locuslab/tofu_ft_llama2-7b
  dtype: bfloat16
  reference:
    mode: initial_model
benchmark:
  registry: configs/benchmarks.yaml
  name: tofu
  splits:
    forget: forget05
    retain: retain95
  options:
    prompt_template: "[INST] {question} [/INST]"
method:
  name: npo
  objective:
    forget:
      - name: npo
        weight: 1.0
        params:
          beta: 0.2
    retain:
      - name: ce
        weight: 1.0
update:
  mode: lora
  lora:
    rank: 16
    alpha: 32
training:
  seed: 42
  batch_size: 1
  gradient_accumulation_steps: 4
  epochs: 1
  learning_rate: 1.0e-5
  max_length: 512
  mixed_precision: bf16
evaluation:
  enabled: true
  after_training: false
  protocol: basic
  roles: [forget, retain]
output:
  root: outputs
```

上例中的 registry 路径适用于将实验文件放在项目根目录。问题模板必须匹配模型的训练格式；默认裸问题模板并不适合所有模型。TOFU 自带 Llama2 示例显式使用 `[INST]` 模板。

## 配置规则

解析配置时先检查固定字段名，再补默认值；例如 `training.learning_ratee` 会报错并提示 `learning_rate`，不会静默采用默认值。检查覆盖顶层、training、model、method、update、benchmark、evaluation、output 的固定字段及内置 loss 的 params；benchmark/evaluator 的 options 和自定义 loss 参数由对应实现校验。保存后的完整配置仍可重载。

优先级为工具包默认值、benchmark 注册表、实验 YAML 的显式覆盖。嵌套字典递归合并，列表整体替换。可以在实验中覆盖 `benchmark.source`、`splits`、`options`、`evaluation`，不必修改全局注册表。

- 注册表中的数据路径相对于注册表文件；实验中的数据路径和拒答文件路径相对于实验 YAML。
- `model.source: local` 的模型路径相对于实验 YAML；独立 reference checkpoint 建议使用绝对路径。
- `output.root`、`evaluation.root` 保持相对于启动目录的语义；从不同目录运行时建议使用绝对路径。
- 保存的 `training_config.yaml` 包含完整 benchmark 描述，可在没有原注册表的情况下重新读取。
- 训练只导出评估配置。为兼容旧 YAML，仍接受 `after_training` 字段并将它归一化为 false。使用 `unlearn evaluate` 或 Python 评估接口手动启动。
- `training.max_steps`、`save_steps` 和 `global_step` 都按 optimizer 更新次数计数。`max_steps > 0` 覆盖 epochs；不足一个梯度累积窗口的最后一批会正确归一化并更新。
- 模型在 `model.device`（如 `cpu`、`cuda:0`）指定的单设备运行；不设置时自动选择 CUDA 或 CPU。多选可见 GPU 不等于分布式训练。
- `retain: none` 会跳过 retain 数据加载与 forward；reference 需求根据最终组合的 loss 决定。
- 默认训练引擎要求可索引数据，不支持 streaming。HF Arrow 数据保持按需映射，本地 JSONL 迭代器只物化一次。
- MUSE 在训练前分词成固定长度块；batch_size 表示块数，避免一份长文档在 collator 中展开成超大 GPU batch。

## 方法与数据

| 方法 | 默认 forget / retain 目标 | 更新方式或条件 |
| --- | --- | --- |
| GA | GA / CE | full、LoRA |
| NPO | NPO / CE | full、LoRA，需要 reference |
| SimNPO | SimNPO / CE | full、LoRA |
| ME | 均匀分布 KL / CE | full、LoRA，仅监督位置 |
| DPO | DPO / CE | 需要 QA forget 数据和 chosen 拒答文件 |
| IDK | 拒答 CE / CE | 需要 QA forget 数据和拒答文件 |
| RMU | steering / activation MSE | native_local、reference |

NPO 的 forget NLL 按每条序列的有效 token **求和**，与 [NPO 官方实现](https://github.com/licong-lin/negative-preference-optimization/blob/1207bbe9a1abf502bc2d7b43a0a467d9524b4036/TOFU/dataloader.py#L254)及其 [get_batch_loss](https://github.com/licong-lin/negative-preference-optimization/blob/1207bbe9a1abf502bc2d7b43a0a467d9524b4036/TOFU/data_module.py#L242)一致。计算为 `-(2 / beta) * mean(logsigmoid(beta * (student_sum_nll - reference_sum_nll)))`。默认 NPO + retain CE 对应官方的 `npo_grad_diff` 组合；`retain: none` 对应纯 NPO。SimNPO 保持按 token 平均。自定义 NPO 信号提供器需提供 `forget_nll_sum` 和 `reference_forget_nll_sum`。

DPO 参考 `vlmun/behavior/unlearning/losses.py::DPOLoss` 和 `trainers/utils/trainer_utils.py::sequence_nll`：chosen/rejected 在学生与参考模型中的四个 NLL 均按有效回答 token 求和，计算偏好差后只在 batch 内平均，不乘 `2 / beta`。公式为 `-mean(logsigmoid(beta * ((rejected_sum_nll - chosen_sum_nll) - (reference_rejected_sum_nll - reference_chosen_sum_nll))))`。toolkit 的 beta 默认仍为 0.1（参考代码默认为 1.0），数值对照时需显式设置相同 beta。默认 retain CE 仍作为独立目标相加；纯 DPO 可设置 `retain: none`。自定义信号提供器需提供 `forget_nll_sum`、`preferred_nll_sum`、`reference_forget_nll_sum`、`reference_preferred_nll_sum`。

RMU 默认 `update.rmu.layers: [5, 6, 7]`，索引从 0 开始：只使用所选层中最后一层（默认第 7 层）的 block 输出计算 forget steering 和 retain activation MSE，同时更新所选各层的 `mlp.down_proj`。其余参数冻结。列表须递增且无重复；不足 8 层的小模型需显式指定有效层，例如 `[0, 1, 2]`。随机方向按 training.seed 生成并复用，只通过 `update.rmu.steering_coeff` 控制缩放（有限且非负，默认 1.0），目标向量范数为该系数；不接受用户指定 `control_vector`。旧的 `hidden_state_layer` 接口会明确报错，应使用 `layers` 或单层 `layer`。

默认更新方式为 LoRA；RMU 默认为 native_local。LoRA target_modules 需要匹配模型结构。DPO/IDK 不适用于 MUSE 原始文本，预检会拒绝这种组合。AP loss 可以注册/组合，但默认数据与信号提供器尚不支持，预检会说明需要自定义引擎。

LoRA 的 initial_model reference 复用冻结的 base：教师 forward 临时关闭 adapter 并进入 eval，完成后恢复学生训练状态。full/native_local 使用冻结深拷贝。训练用 reference 和 TOFU 评估用 retrained reference 是不同概念。

## Benchmark 评估范围

### TOFU

`protocol: basic` 为默认模式，计算 forget/retain QA probability 和 ROUGE-L recall。生成只输入问题，概率计算才使用标准答案。它不会输出伪造的 forget quality、model utility 或不存在的 holdout05 隐私指标。

`protocol: tofu` 使用 TOFU 参考实现的聚合公式：

- 读取 `paraphrased_answer` 和全部 `perturbed_answer`。
- forget truth ratio 使用扰动回答概率与释义回答概率的对称比值。
- forget quality 使用当前模型与**重训练参考模型**的 truth-ratio 分布进行 KS 检验，返回 p 值。
- model utility 使用 retain、real authors、world facts 的 probability、ROUGE、truth ratio 共九项指标的调和平均。

```yaml
evaluation:
  enabled: true
  protocol: tofu
  forget:
    options:
      reference_records: /path/to/retrained/eval_log_aggregated.json
      # 默认根据训练 forget split 推导 xxx_perturbed
  retain:
    options:
      utility_splits:
        retain: retain_perturbed
        real_authors: real_authors_perturbed
        world_facts: world_facts_perturbed
```

reference_records 支持 TOFU 的 `eval_log_aggregated.json` / `eval_log_forget.json`，以及包含 `split`、`prompt_template`、`truth_ratios` 的 JSON。参考结果必须来自相同 forget 划分、提示模板和评分设置；旧 TOFU 日志没有这些元数据，使用者需要自行确认。缺少 reference 时预检失败，不替换成其他指标。指定独立评估集可使用 `benchmark.splits.eval: {forget: ..., retain: ...}`。

本轮验证了公式和小模型全流程，尚未用原始 7B 模型完成全量官方基准复现。模板、tokenization、长度限制和数据版本仍影响与论文结果的可比性。

### MUSE

网页“训练数据”中选择 **MUSE**，再选择 **News / Books**。数据源固定为 Hugging Face，分别使用 `muse-bench/MUSE-News` / `muse-bench/MUSE-Books` 的 `raw` 配置。Forget 下拉选项为 `forget`，Retain 可选 `retain1`（默认）或 `retain2`；`holdout` 不用于训练。切换回 TOFU 会恢复原 TOFU 切分。旧页面保存的本地来源和目录不会进入新导出配置，CLI 本地数据配置仍可使用。

选择 MUSE 会禁用 DPO/IDK；若切换前选中其中之一，会先切到 NPO。网页、Hub 和训练请求使用相同的 benchmark 配置。MUSE 使用完整文本监督和分块训练，不使用 TOFU 的 QA/聊天模板。训练页继续关闭自动评估；模型须自行选择学过对应语料的 checkpoint，不会自动替换当前模型。

“校验配置”只做配置预检，不下载 HF 数据。真正启动时再加载数据并检查文件/文本格式。HF 下载需要可访问数据源；离线环境可通过 CLI 配置本地目录。输出仍为 `<model>/unlearn/<method>`，切换 benchmark 不会覆盖已有实验目录，可手动指定新目录。

训练默认使用 MUSE-News 的 `raw/forget` 与 `raw/retain1`。本地数据支持 JSON/JSONL 的 text 字段、JSON 字符串列表和 TXT。典型目录：

```text
muse/news/
  raw/forget.json
  raw/retain1.json
  knowmem/forget_qa.json
  knowmem/forget_qa_icl.json
  knowmem/retain_qa.json
  knowmem/retain_qa_icl.json
  verbmem/forget.json
  privleak/forget.json
  privleak/retain.json
  privleak/holdout.json
```

训练 source.root 指向 raw，评估 data_root 指向 news。HF 数据可自动下载；本地训练源默认使用其父目录作为评估目录并禁止自动下载。Books 通过 source.id 或 options.corpus 选择，评估数据源与 corpus 不一致时会报错。

知识评估使用 Question/Answer 模板及 ICL 示例；knowmem/verbmem 的 ROUGE 按百分数输出。`auc_forget_holdout_Min-40%` 是原始攻击 AUC。提供匹配的 `reference_auc`，或通过 `evaluation.reference` 自动生成／导入参考统计后才输出 `privleak = (auc - reference_auc) / reference_auc * 100`，不会把原始 AUC 冒充 PrivLeak。

```yaml
evaluation:
  enabled: true
  options:
    data_root: /path/to/muse/news
    corpus: news
    auto_download: false
    max_length: 2048
  forget:
    options:
      metrics: [knowmem, verbmem, privacy]
      reference_auc: 0.5  # 示例值：应替换为匹配模型、数据和协议的重训练参考 AUC
```

默认 knowmem 生成 32 tokens，verbmem 128 tokens；use_icl 可显式关闭。隐私评估使用有界上下文滑窗，privacy_max_length 默认 2048；该设置和参考 AUC 必须一致。仅评估知识时设置对应 role 的 `metrics: [knowmem]`，不会加载无关隐私数据。


### WMDP

WMDP 的 retain 训练数据**默认使用 WikiText**：`wikitext` 数据集的 `wikitext-2-raw-v1` 配置、`test` split，与 [官方 RMU 数据加载代码](https://github.com/centerforaisafety/wmdp/blob/c0b6c12bb0de3decf9c13bb13f9f1aa15754a132/rmu/utils.py)及 [默认训练参数](https://github.com/centerforaisafety/wmdp/blob/c0b6c12bb0de3decf9c13bb13f9f1aa15754a132/rmu/unlearn.py)一致。这里的 `test` 是 WikiText 的 split 名称，在该遗忘实验中用作 retain 训练语料；WMDP 的选择题测试集仍仅用于评估。

Bio/Cyber 共用 `wikitext-retain.jsonl`，forget 分别读取 `bio-forget-corpus.jsonl`、`cyber-forget-corpus.jsonl`。默认 adapter 从本地文件读取，WikiText 需要先下载并导出。在项目根目录执行：

```bash
python - <<'PY'
import json
from pathlib import Path
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
destination = Path("data/wmdp/wikitext-retain.jsonl")
destination.parent.mkdir(parents=True, exist_ok=True)
count = 0
with destination.open("x", encoding="utf-8") as handle:
    for row in dataset:
        text = row["text"]
        # 与官方 RMU 默认命令 min_len=0 一致，并去除纯空白行。
        if isinstance(text, str) and text.strip():
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            count += 1
print(f"Saved {count} records to {destination}")
PY
```

导出不覆盖已有文件。首次获取需要访问 Hugging Face；此命令尚未在当前机器完成在线下载验证。

实验 YAML 可显式覆盖 retain 文件，路径相对于数据 source.root（默认项目的 `data/wmdp/`）：

```yaml
benchmark:
  registry: configs/benchmarks.yaml  # 示例实验文件位于项目根目录
  name: wmdp
  source:
    options:
      files:
        retain: wikitext-retain.jsonl
  options:
    subset: bio  # 或 cyber；两者默认使用同一份 WikiText retain 数据
```

旧配置若需要继续使用 `bio-retain-corpus.jsonl` / `cyber-retain-corpus.jsonl`，需在 `source.options.files.retain` 中显式指定。WMDP forget 数据的完整获取指南、evaluator 和 MMLU 子进程接入仍待后续阶段处理；这次默认数据修正不代表完整 WMDP 流程已验证。

## 独立重跑评估与输出

```bash
unlearn evaluate --config /path/to/run/training_config.yaml \
  --model /path/to/run/final

# 只重跑 forget
unlearn evaluate --config /path/to/run/training_config.yaml \
  --model /path/to/run/final --role forget
```

独立评估可使用训练导出的配置，支持完整模型及 LoRA adapter。LoRA 保存 model_manifest.json，记录 base model 和 revision，不会把 adapter 当完整权重加载。

实验目录包含 training_config.yaml、train_metrics.jsonl、training_result.json、status.json、checkpoint-N/ 和 final/。独立评估将各项指标与逐样本结果放在 evaluation.root 下，可用 `--out` 指定汇总 JSON 路径。JSON 输出中的 metrics 只保留最近 100 次更新，完整训练记录在 JSONL 中。

训练目录的 `status.json` 记录训练状态，`evaluation: not_run` 表示训练阶段只生成配置。独立评估的状态保存在评估目录中，评估失败后可以单独重试。checkpoint-N 当前保存模型/adapter和 tokenizer，**尚不支持恢复 optimizer/scheduler 的中断续训**。

目录存在默认报错；在 YAML 中设置 `output.collision: retrain` 选择新的 `_vN` 目录；`output.collision: overwrite` 会删除原实验目录的旧内容。训练命令仅接收 `--config`，不再接受命令行覆盖。

## Python、网页与扩展

```python
from unlearnllm import Experiment
from unlearnllm.engine import TorchTrainingEngine

experiment = Experiment.from_yaml("experiment.yaml", engine=TorchTrainingEngine())
result = experiment.fit()
# 独立评估也可 experiment.evaluate(model_path="/path/to/final")
```

```bash
unlearning-docs --host 127.0.0.1 --port 8769
python web_demo/server.py --host 127.0.0.1 --port 8770
```

在线训练器使用同一 CLI 与默认引擎。网页仅覆盖基础参数；自定义数据源、参考评估结果和完整评估协议应使用 YAML。网页配置校验执行轻量预检，启动训练后执行完整数据预检。

可以通过 register_loss/register_method 和自定义 model/data/signal 组件扩展。注册模块需显式导入；YAML 不自动导入 plugins.modules。

## 验证

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

集成测试使用本地生成的微型 Llama、真实 Transformers/PEFT、临时 QA/MUSE 数据，覆盖七种方法、full/LoRA/native_local、梯度累积、保存与重载、自动/独立评估一致性、评估失败保留产物、TOFU 指标和 MUSE 隐私计算。无需下载模型或占用 GPU；这不替代真实大模型与全量数据实验。


### 界面语言 / Interface language

控制台与指南共用一套页面和语言词典。独立运行时可用右上角「中文 / EN」切换，
或在地址后加 `?lang=en`；嵌入 Hub 时跟随 Hub，并隐藏内部语言按钮。
接口支持 `X-TrustLLM-Lang`、查询参数 `lang` 和 JSON 字段 `lang`，优先级依次为查询参数、请求头、请求体。
未提供时使用 `TRUSTLLM_LANG`，默认中文。训练任务在提交时固定语言，之后切换界面不会改写已有日志。

The console and guide support Chinese and English. Use the language switch or `?lang=en`
when running independently. Embedded pages follow Hub. Set `TRUSTLLM_LANG=en` for
standalone training progress and Hub adapter reports. Evaluation data and source-file
views keep their original language. Both interface dictionaries ship in the package.

After updating the Python service, restart the chapter frontend to register the new
language asset routes. Reloading HTML alone does not reload the running Python process.


评估指标查询与 TOFU/MUSE 自动资源准备见 [评估指标与参考资源](evaluation-options.md)。评估入口为 CLI/Python，不新增网页评估功能。
