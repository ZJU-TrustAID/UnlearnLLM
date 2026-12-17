# UnlearnLLM: Machine Unlearning for Large Language Models

[中文版](README.md)

`UnlearnLLM` accompanies the machine unlearning section of the open textbook 《可信大模型 · 模型篇》. It composes forget and retain objectives, runs real training, saves model artifacts, and evaluates changes in target memory and retained capabilities.

- **Programmatic use:** configure models, benchmarks, objectives, and training settings through YAML or Python. Independent evaluation supports TOFU/MUSE metric selection, reports, and reference management.
- **Interactive workbench:** configure and launch real training in a browser, inspect logs, stop jobs, and locate artifacts. The frontend provides training only; evaluation runs separately through CLI/Python. It does not replay preset training results.

Start from a checkpoint that has actually learned the target data. Decreasing training loss, producing refusals, or successfully saving weights does not by itself establish successful unlearning.

## Installation

Python 3.10 or newer and Conda are required. After obtaining the code, run these commands from the toolkit root containing `setup.sh`, `pyproject.toml`, and `web_demo/`:

```bash
bash setup.sh
conda activate unlearnllm
```

The script creates or reuses a Python 3.11 environment, installs training and basic TOFU/MUSE evaluation dependencies, and checks the environment. It does not train or download model weights. GPU training requires a compatible NVIDIA driver and sufficient memory. The frontend needs neither Node.js nor a separate build.

Models may be local directories or Hugging Face IDs. CLI/Python use the HF cache by default; web/Hub configurations retain shared model directory handling. Download permissions, gated tokenizers, and reference resources are described in the benchmark guides. See [common training options](docs/training-options.md) for devices and paths.

Local model, data, reference and output paths may be relative. YAML paths use the YAML directory; explicit Python paths use the working directory when the instance is created; web paths use the toolkit root. See the [portable deployment guide](docs/relative-paths.md) and [local TOFU](examples/local/tofu_npo.yaml) / [MUSE](examples/local/muse_npo.yaml) YAML examples.

## Updating This Chapter

With the `unlearnllm` environment active, run from the repository root:

```bash
python scripts/one_click_update.py --component unlearning
```

The script runs `git fetch` and `git merge --ff-only` only on the `main` branch, with a clean worktree and an `origin` that points to this repository, and then installs missing dependencies into the current Python environment (`pip install -e ".[model,train,test]"`). It never stashes, resets, or force-pulls. Restart any running service afterwards. The version button in the bottom-right corner of the workbench only checks the version; updating still takes the command above, or a manual `git pull` followed by `bash setup.sh`.

## Available Forget and Retain Objectives

### Forget objectives

| Method | `forget_loss.name` | Core algorithm settings | Guide |
| --- | --- | --- | --- |
| GA | `ga` | `weight` | [Gradient Ascent](docs/methods/ga.md) |
| NPO | `npo` | `beta`, `weight`, initial reference | [Negative Preference Optimization](docs/methods/npo.md) |
| SimNPO | `simnpo` | `beta`, `gamma`, `weight` | [Simple Negative Preference Optimization](docs/methods/simnpo.md) |
| ME | `me` | `weight`, implemented as `KL(U ∥ p)` | [Maximum Entropy](docs/methods/me.md) |
| DPO | `dpo` | `beta`, `chosen_path`, `weight` | [Direct Preference Optimization](docs/methods/dpo.md) |
| IDK | `idk` | `refusal_path`, `weight` | [I Don't Know](docs/methods/idk.md) |
| RMU | `rmu` | `layers`, `steering_coeff`, `weight`, `retain_weight` | [Representation Misdirection for Unlearning](docs/methods/rmu.md) |

Every method guide includes complete YAML, parameter meanings and defaults, permitted ranges, strength adjustment, commands, Python examples, and evaluation steps. NPO uses summed answer NLL; SimNPO uses mean answer NLL. Parameters with the same name should not be assumed to have the same scale across objectives.

### Retain objectives

| Objective | YAML | Availability |
| --- | --- | --- |
| CE | `retain_loss: {name: ce, weight: 1.0}` | Supervision on retained data for ordinary methods |
| KL | `retain_loss: {name: kl, temperature: 1.0, weight: 1.0}` | Match initial reference distributions; requires a reference |
| Disabled | `retain_loss: null` | Supported by CLI/Python; Python uses `None` |
| Fixed RMU representation MSE | Omit `retain_loss`; use `forget_loss.retain_weight` | Added internally for RMU; CE/KL/MSE objects cannot be selected independently |

Ordinary methods support LoRA or full updates and CE, KL, or no retain loss. RMU requires `native_local` updates, supports neither LoRA nor full updates, and uses fixed MSE in the web frontend. CLI/Python can explicitly disable its retain term with null/None.

Use `forget_loss.weight` and `retain_loss.weight` for ordinary objectives. RMU uses `forget_loss.weight` and `forget_loss.retain_weight`. Beta, gamma, and steering coefficients modify the internal objective, rather than acting as interchangeable loss weights. See [retain losses and strength adjustment](docs/retain-losses.md) for formulas, zero weights, disabling, and overrides.

## Programmatic Use

| Function | Python API | CLI |
| --- | --- | --- |
| Training | `Unlearner(...).train()` | `unlearn train --config ...` |
| Configuration checks | `unlearner.config` / `validate()` | `unlearn resolve` / `validate` |
| Evaluation | `BenchmarkEvaluator`, `TofuEvaluator`, `MuseEvaluator` | `unlearn evaluate --config ...` |
| Metric help | See benchmark configuration guides | `unlearn metric --benchmark tofu` / `muse` |

### Command-line training

Training settings come exclusively from YAML. The [complete NPO + KL example](examples/methods/npo.yaml) contains model, data, devices, and runtime settings. Its algorithm section is:

```yaml
forget_loss:
  name: npo
  beta: 0.1
  weight: 1.0
retain_loss:
  name: kl
  temperature: 1.0
  weight: 1.0
```

Edit the full YAML for your model and physical GPUs, then run:

```bash
unlearn validate \
    --config examples/methods/npo.yaml \
    --config-only
unlearn train \
    --config examples/methods/npo.yaml
```

The configuration-only check does not download training data or load models, and does not establish resource availability. Other method guides link their complete examples:

```bash
unlearn train \
    --config examples/methods/rmu.yaml
```

Training CLI options do not override learning rate or model settings. Existing output directories are rejected by default; change `output.root` for comparison runs. The terminal displays actual stages, progress, and the model artifact path.

### Python API

Use `Config(yaml_path="examples/methods/npo.yaml")` to load the YAML unchanged. Pass only the fields you want to override in the same call.

Each example runs independently. Choose a method and adjust the GPU index for your machine. Set `gpus=[]` to inherit the visible devices.

[GA](#ga) · [NPO](#npo) · [SimNPO](#simnpo) · [ME](#me) · [DPO](#dpo) · [IDK](#idk) · [RMU](#rmu)

#### GA

Adjust the forget weight while retaining cross-entropy (CE) on the retain set.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/ga.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_ga",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### NPO

Override NPO’s `beta` and the KL retain weight. The KL temperature comes from the YAML.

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
print(result.evaluation_config_path)
unlearner.close()
```

#### SimNPO

Use `beta` and `gamma` to scale and shift the length-normalized objective.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/simnpo.yaml",
    forget_loss={
        "beta": 0.2,
        "gamma": 0.1,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_simnpo",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### ME

Use `weight` to adjust the loss that pushes predictions toward a uniform distribution at forget positions.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/me.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_me",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### DPO

Adjust `beta` and keep the preferred answers from the YAML’s `chosen_path`.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/dpo.yaml",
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
    output_dir="outputs/python_dpo",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### IDK

Adjust the refusal loss weight and keep the refusal file specified by `refusal_path` in the YAML.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/idk.yaml",
    forget_loss={
        "weight": 0.8,
    },
    retain_loss={
        "weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_idk",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### RMU

RMU uses representation MSE for retention. Set `retain_weight` inside `forget_loss` and omit the separate `retain_loss` argument.

```python
from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/methods/rmu.yaml",
    forget_loss={
        "layers": [5, 6, 7],
        "steering_coeff": 1.5,
        "retain_weight": 0.5,
    },
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
    },
    gpus=[0],
    output_dir="outputs/python_rmu",
)

unlearner = Unlearner(config=config)
result = unlearner.train(on_event=show_log)
print(result.model_path)
unlearner.close()
```

#### Standalone scripts

See [configuration precedence](docs/training-options.md#5-python-配置及优先级) for how Python overrides interact with YAML defaults.

Each method has an argument-free script. Edit the code and run it directly:

```bash
python examples/methods/train_npo.py
python examples/methods/train_rmu.py
```

All seven scripts are linked from their method guides. Call `unlearner.close()` to release training resources. `cancel()` may be called from another thread or a callback.

## Artifacts and Results

New examples use `output.layout: direct`. LoRA saves an adapter and tokenizer; full/RMU updates save a complete model. Training directories also include:

- `training_config.yaml`: resolved training configuration.
- `training_result.json`: actual model path and execution results.
- `evaluation_config.yaml`: standalone evaluation configuration; creating it does not start evaluation.
- Status, training metrics, and logs. Python's `TrainingResult.log_path` identifies its actual log location.

The NPO method example writes `outputs/method_npo/`; the TOFU benchmark example writes `outputs/tofu_npo/`. Older layouts may add a run name or `final/`; use the returned path. Training loss describes optimization, not benchmark unlearning success.

## Benchmarks and Independent Evaluation

| Benchmark | Scope | Guide |
| --- | --- | --- |
| TOFU | Fictional author QA; Forget 1%/5%/10% with corresponding retain partitions; target forgetting and other knowledge preservation | [TOFU workflow](docs/benchmarks/tofu.md) |
| MUSE | News/Books raw text; knowledge memory, verbatim memory, privacy attacks, and retained capabilities | [MUSE workflow](docs/benchmarks/muse.md) |

TOFU QA supports all seven methods. Raw-text MUSE supports GA, NPO, SimNPO, ME, and RMU; DPO/IDK require QA targets. Other existing experiment entry points and historical scope are retained in the [implementation reference](docs/implementation-and-history.md).

First inspect available metrics, defaults, and reference requirements without loading a model:

```bash
unlearn metric
unlearn metric \
    --benchmark tofu
unlearn metric \
    --benchmark muse
```

Training saves the model and `evaluation_config.yaml`. Run `unlearn evaluate` separately when you are ready. Use the YAML from the directory of the run you want to assess. Legacy `after_training: true` settings no longer trigger evaluation.

### TOFU example — generate the evaluation configuration

Run the [TOFU NPO training configuration](examples/benchmarks/tofu_npo.yaml) from the repository root to generate `outputs/tofu_npo/evaluation_config.yaml`. For an existing run, use its own file. The earlier NPO method example writes to `outputs/method_npo/`, and its Python counterpart uses `outputs/python_npo/`. Python training returns the exact path in `result.evaluation_config_path`.

```bash
unlearn train \
    --config examples/benchmarks/tofu_npo.yaml
```

#### Editing `evaluation_config.yaml`

This excerpt shows selected fields from the generated file. Edit those fields in place, keeping the model source, splits and other settings. Relative paths resolve from the YAML directory.

```yaml
evaluation:
  protocol: tofu
  roles: [forget, retain]
  metrics:
    - probability
    - rouge_l
    - truth_ratio
    - model_utility
  root: ./evaluation
  options:
    auto_download: true
    batch_size: 1
    scoring_mode: official
output:
  model_path: .
```

| Field | Purpose |
|---|---|
| `output.model_path` | Model or LoRA adapter to score. Here `.` is the run directory. `model.name_or_path` records the initial model. |
| `evaluation.protocol`, `roles` | Apply the TOFU protocol to the forget and retain sets. |
| `evaluation.metrics` | Select metrics in YAML or override the list for one run with CLI `--metrics` or Python `metrics=`. |
| `evaluation.options` | `auto_download` fetches missing evaluation data, `batch_size` sets the batch size, and `scoring_mode` selects the scoring convention. |
| `evaluation.root` | Directory for detailed results. Choose a fresh directory for a repeat run to preserve earlier results. |

#### Run evaluation

Choose either the CLI or Python. Both read the checkpoint path from the same YAML file.

```bash
unlearn evaluate \
    --config outputs/tofu_npo/evaluation_config.yaml \
    --out outputs/tofu_evaluation.json
```

```python
from unlearnllm.evaluation import TofuEvaluator

evaluator = TofuEvaluator(
    config="outputs/tofu_npo/evaluation_config.yaml",
)
report = evaluator.evaluate()
print(report)
report.save(path="outputs/tofu_evaluation.json")
```

#### Read the report

Compare `results.forget.metrics` and `results.retain.metrics` in `outputs/tofu_evaluation.json`, or read both groups with `report.to_dict()["results"]`. Under `evaluation.root`, find the benchmark and model directory and check `summary.json` and `manifest.json`. The `--out` flag selects the report file. For a repeat run, also change `evaluation.root` or pass a new `--output-root`.

| TOFU metric | Interpretation |
|---|---|
| `probability` | Probability assigned to the reference answer. |
| `rouge_l` | Longest common subsequence recall against the reference answer. |
| `truth_ratio` | Relative preference for correct and perturbed answers. |
| `model_utility` | Combined performance on retain, real authors and world facts. |
| `forget_quality` (optional) | Distribution comparison with a matched retain-only reference. Forget 5% requires a retain95 model or matching statistics. |

Check retained ability alongside forgetting to detect general degradation. See the [TOFU script](examples/evaluation/evaluate_tofu.py) and [evaluation settings and references](docs/evaluation-options.md).

### MUSE News

Standalone Python scripts are available for [News](examples/evaluation/evaluate_muse_news.py) and [Books](examples/evaluation/evaluate_muse_books.py).

Training

```bash
unlearn train \
    --config examples/benchmarks/muse_news_npo.yaml
```

Independent evaluation

```bash
unlearn evaluate \
    --config outputs/muse_news_npo/evaluation_config.yaml \
    --out outputs/muse_news_evaluation.json
```

### MUSE Books

Training

```bash
unlearn train \
    --config examples/benchmarks/muse_books_npo.yaml
```

Independent evaluation

```bash
unlearn evaluate \
    --config outputs/muse_books_npo/evaluation_config.yaml \
    --out outputs/muse_books_evaluation.json
```

MUSE News and Books use BF16 on one device by default and report KnowMem-F/R, VerbMem-F and attack AUC. To compute PrivLeak, select it explicitly and supply a matching BF16 reference. The published reference requires FP32 and matching model lineage, data, tokenizer and scoring protocol. See the [MUSE guide](docs/benchmarks/muse.md#7-privleak-的参考与自动匹配).

Evaluation currently loads on one device and does not inherit web training GPU selections. Detailed results are saved under the configured evaluation root; `--out` adds a summary JSON. Follow the guides for model/tokenizer authorization, references, and memory requirements. Subset, incomplete, and smoke-test results are not full official reproductions.

## Interactive Workbench

```bash
python web_demo/server.py --port 8770
```

Open <http://127.0.0.1:8770>. `--host` and `--port` select the listening address and port. The standalone UnlearnLLM header provides reset and Chinese/English switching; an embedded page uses Hub controls.

Configure the environment, method, data, parameters, and output directory before starting. Choose TOFU or MUSE, CE/KL/disabled retain loss for ordinary methods, or RMU's fixed MSE weight and layers. Opening the page does not load a model. Start initiates real training; Stop terminates the task. Refresh restores the form and reconnects to the current job without resubmitting training.

The frontend provides training only. Use CLI/Python for evaluation. See the [demo guide](web_demo/README.md) and [training workbench notes](docs/training-options.md#7-训练工作台).

## Repository Guide

| Path | Contents |
| --- | --- |
| `src/unlearnllm/` | Training API, losses, adapters, update strategies, evaluation, and frontend |
| `examples/methods/` | Seven complete YAML configurations and argument-free Python scripts |
| `examples/benchmarks/` | TOFU and MUSE News/Books training configurations |
| `docs/methods/` | Algorithm parameters, strength adjustment, and method usage |
| `docs/benchmarks/` | Data, models, training, independent evaluation, and result interpretation |
| `configs/evaluation/` | Standalone TOFU/MUSE evaluation configurations |
| `web_demo/` | Standalone workbench launcher |
| `tests/` | Configuration, loss, training, evaluation, process, and frontend tests |

Detailed guides currently use Chinese. See [common training settings](docs/training-options.md), [retain objectives](docs/retain-losses.md), [evaluation protocols](docs/evaluation.md), and [metric/reference options](docs/evaluation-options.md).

See the [documentation verification record](docs/documentation-verification.md) for the checks performed and their limits.
