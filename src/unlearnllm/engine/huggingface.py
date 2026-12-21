"""A decoupled Hugging Face training engine with model dispatch support."""

from __future__ import annotations

from ..lang import terminal_tr as tr

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..objectives import build_objective
from ..runtime.reference import ReferenceModel
from ..runtime.devices import resolve_device, apply_visible_devices, model_input_device
from ..updates import UPDATE_STRATEGIES
from .data import build_default_data_module
from .signals import CausalLMSignalBuilder


@dataclass
class ModelBundle:
    model: Any
    tokenizer: Any


class HuggingFaceModelFactory:
    def load(self, spec) -> ModelBundle:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Hugging Face training requires torch and transformers") from exc
        config = spec.raw.get("model") or {}
        path = config.get("name_or_path")
        if not path:
            raise ValueError("model.name_or_path is required")
        from ..model_paths import resolve_model_path, resolve_tokenizer

        device_map = config.get("device_map")
        if config.get('device') == 'mps':
            device_map = None
        if config.get("device") == "cpu" and device_map == "auto":
            device_map = {"": "cpu"}
        if device_map is None:
            device = resolve_device(config.get("device", "auto"))
            if device.startswith("cuda:"):
                torch.cuda.set_device(device)

        # Check access to a separately hosted tokenizer before fetching weights.
        tokenizer = None
        if config.get("tokenizer"):
            tokenizer_path = resolve_tokenizer(config["tokenizer"], config.get("tokenizer_revision"), model=config)
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        path = resolve_model_path(path, config.get("revision"), source=config.get("source"),
                                  local_dir=config.get("local_dir"), require_tokenizer=tokenizer is None)
        print(f"Model placement: {device_map if device_map is not None else device}", flush=True)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(path, revision=config.get("revision"))
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if spec.raw.get("benchmark", {}).get("options", {}).get("prompt_template") == "auto":
            from ..prompting import remember_auto_format
            print(f"QA prompt format: {remember_auto_format(tokenizer)}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            revision=config.get("revision"),
            torch_dtype=config.get("dtype", "auto"),
            **({"device_map": device_map} if device_map is not None else {}),
        )
        if device_map is None:
            model.to(device)
        placement = getattr(model, "hf_device_map", {})
        targets = {str(value) for value in placement.values()}
        if "disk" in targets or ("cpu" in targets and any(value != "cpu" for value in targets)):
            raise ValueError("Training requires weights resident on GPUs (or entirely on CPU); auto offload is unsupported. Select more GPUs or a smaller model.")
        print(f"Resolved device map: {placement}", flush=True)
        return ModelBundle(model=model, tokenizer=tokenizer)


class TorchTrainingEngine:
    """Generic training loop composed from model/data/signal components."""

    def __init__(
        self,
        *,
        model_factory=None,
        data_factory: Callable | None = None,
        signal_builder=None,
        evaluator=None,
    ):
        self.model_factory = model_factory or HuggingFaceModelFactory()
        self.data_factory = data_factory or build_default_data_module
        self.signal_builder = signal_builder
        self.evaluator = evaluator

    def validate(self, spec):
        from ..validation import validate_experiment

        if spec.raw['model'].get('device') == 'mps':
            resolve_device('mps')
        return validate_experiment(spec, check_data=self.data_factory is build_default_data_module)

    def fit(self, spec):
        from ..progress import phase
        apply_visible_devices(spec.raw.get("model", {}).get("visible_devices", []))
        with phase("msg.initializing.pytorch.transformers"):
            import torch
            from transformers import set_seed

        training = spec.raw.get("training") or {}
        set_seed(int(training.get("seed", 42)))
        with phase("msg.loading.model", spec.raw["model"]["name_or_path"]):
            bundle = self.model_factory.load(spec)
        update_config = spec.raw.get("update") or {}
        method = spec.method
        strategy = UPDATE_STRATEGIES.get(str(update_config.get("mode", method.default_update_mode)).lower())
        if strategy is None:
            raise ValueError(f"Unknown update mode: {update_config.get('mode')!r}")
        strategy().validate(method, update_config)
        model = strategy().prepare(bundle.model, update_config)
        with phase("msg.preparing.reference.model", spec.method.name.upper()):
            reference = ReferenceModel.from_spec(model, spec)
        objective = build_objective(spec.objective)
        training = spec.raw.get("training") or {}
        rmu_config = dict(update_config.get("rmu") or update_config.get("native_local") or {})
        signal_builder = self.signal_builder or CausalLMSignalBuilder(
            layer=rmu_config.get("layer"),
            layers=rmu_config.get("layers"),
            seed=int(training.get("seed", 42)),
            steering_coeff=float(rmu_config.get("steering_coeff", 1.0)),
        )
        with phase("msg.preparing.training.batches", tr("msg.tokenization.text.chunking")):
            data = self.data_factory(spec, bundle.tokenizer)
        device = model_input_device(model)
        optimizer = self._build_optimizer(model, spec)
        epochs = float(training.get("epochs", 1))
        accumulation = int(training.get("gradient_accumulation_steps", 1))
        max_steps = int(training.get("max_steps", 0))
        updates_per_epoch = math.ceil(data.steps_per_epoch / accumulation)
        full_epochs = math.floor(epochs)
        partial_batches = math.ceil((epochs - full_epochs) * data.steps_per_epoch)
        total_steps = max_steps or full_epochs * updates_per_epoch + math.ceil(partial_batches / accumulation)
        if max_steps:
            epochs = math.ceil(max_steps / updates_per_epoch)
        scheduler = self._build_scheduler(optimizer, training, total_steps)
        save_steps = int(training.get("save_steps", 0))
        precision = str(training.get("mixed_precision", "no")).lower()
        autocast_dtype = torch.bfloat16 if precision in {"bf16", "bfloat16"} else torch.float16
        use_autocast = precision in {"bf16", "bfloat16", "fp16", "float16"} and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=precision in {"fp16", "float16"} and device.type == "cuda")
        global_step = micro_step = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        metrics = []
        run_dir = Path(spec.output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train_metrics.jsonl"
        print(tr("msg.phase.starting.training.optimization.steps.gradient.accumula", p0=spec.method.name.upper(), p1=total_steps, p2=accumulation), flush=True)
        from tqdm.auto import tqdm
        with log_path.open("w", encoding="utf-8") as log, tqdm(
            total=total_steps, desc=tr("msg.training"), unit="step", disable=False,
            dynamic_ncols=False, ncols=120, mininterval=0.2,
        ) as progress:
            for epoch in range(math.ceil(epochs)):
                window_loss = 0.0
                epoch_batches = data.steps_per_epoch if max_steps or epoch < full_epochs else partial_batches
                for batch_index, batch in enumerate(data.iter_epoch(epoch)):
                    if batch_index >= epoch_batches:
                        break
                    window_start = (batch_index // accumulation) * accumulation
                    window_size = min(accumulation, epoch_batches - window_start)
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
                        context = signal_builder.build(
                            model,
                            reference if objective.requirements.needs_reference else None,
                            batch,
                            objective.requirements,
                            device=device,
                        )
                        result = objective.compute(__import__("unlearnllm").LossContext(context))
                        loss = result.value / window_size
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite training loss at micro step {micro_step + 1}")
                    scaler.scale(loss).backward()
                    micro_step += 1
                    window_loss += float(result.value.detach().item()) / window_size
                    if (batch_index + 1) % accumulation and batch_index + 1 != epoch_batches:
                        continue
                    clip = training.get("max_grad_norm")
                    if clip is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    skipped = scaler.get_scale() < old_scale
                    if not skipped:
                        scheduler.step()
                        global_step += 1
                    optimizer.zero_grad(set_to_none=True)
                    metric = {"step": global_step, "micro_step": micro_step, "epoch": epoch + 1,
                              "loss": window_loss, "learning_rate": optimizer.param_groups[0]["lr"],
                              "optimizer_step_skipped": skipped, **result.metrics}
                    log.write(json.dumps(metric) + "\n")
                    log.flush()
                    if not skipped:
                        progress.update(1)
                    else:
                        print(tr("msg.training.gradient.overflow.skipping.this.optimization.update"), flush=True)
                    metrics.append(metric)
                    metrics = metrics[-100:]
                    window_loss = 0.0
                    if not skipped and save_steps and global_step % save_steps == 0:
                        self._save_model(model, bundle.tokenizer, run_dir / f"checkpoint-{global_step}", spec)
                    if max_steps and global_step >= max_steps:
                        break
                if max_steps and global_step >= max_steps:
                    break
        output_dir = run_dir if spec.raw.get("output", {}).get("layout") == "direct" else run_dir / "final"
        with phase("msg.saving.model", str(output_dir)):
            self._save_model(model, bundle.tokenizer, output_dir, spec)
        return {
            "device": str(device),
            "model_path": str(output_dir.resolve()),
            "tokenizer_path": str(output_dir.resolve()),
            "global_step": global_step,
            "micro_step": micro_step,
            "metrics_path": str(log_path.resolve()),
            "metrics": metrics,
        }

    @staticmethod
    def _save_model(model, tokenizer, output_dir: Path, spec=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        if spec is not None:
            from ..paths import local_path
            import os
            def portable(value):
                if not Path(value).is_absolute():
                    return value
                relative = os.path.relpath(value, output_dir)
                return relative if relative.startswith('.') else './' + relative
            manifest = {"format": "peft" if hasattr(model, "peft_config") else "full",
                        "base_model": portable(spec.raw["model"]["name_or_path"]),
                        "revision": spec.raw["model"].get("revision")}
            if spec.raw["model"].get("local_dir"):
                manifest["base_model_local_dir"] = portable(str(local_path(spec.raw["model"]["local_dir"])))
            adapter_path = output_dir/'adapter_config.json'
            if adapter_path.is_file():
                adapter = json.loads(adapter_path.read_text())
                adapter['base_model_name_or_path'] = manifest['base_model']
                adapter_path.write_text(json.dumps(adapter, indent=2)+'\n')
            (output_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _build_optimizer(model, spec):
        import torch

        training = spec.raw.get("training") or {}
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("No trainable model parameters were found")
        return torch.optim.AdamW(
            parameters,
            lr=float(training.get("learning_rate", 1e-5)),
            weight_decay=float(training.get("weight_decay", 0.0)),
        )

    @staticmethod
    def _build_scheduler(optimizer, training: dict[str, Any], total_steps: int):
        import math
        import torch

        kind = str(training.get("lr_scheduler_type", "constant")).lower()
        warmup_steps = int(training.get("warmup_steps", 0))
        if not warmup_steps:
            warmup_steps = int(float(training.get("warmup_ratio", 0.0)) * total_steps)
        warmup_steps = max(0, min(warmup_steps, total_steps))

        def factor(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return max(1e-8, step / warmup_steps)
            if kind == "constant":
                return 1.0
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            if kind == "linear":
                return max(0.0, 1.0 - progress)
            if kind == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            raise ValueError("lr_scheduler_type must be constant, linear, or cosine")

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
