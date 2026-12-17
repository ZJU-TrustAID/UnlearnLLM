"""Resolve, validate, train, and evaluate an experiment."""

from __future__ import annotations

from .lang import terminal_tr as tr, english_terminal

import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .config import load_experiment


@english_terminal
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="unlearn")
    subparsers = parser.add_subparsers(dest="command", required=True)
    metric = subparsers.add_parser('metric', help='list benchmark metrics and special requirements; no model loading')
    metric.add_argument('--benchmark', choices=('tofu','muse'))
    resolve = subparsers.add_parser("resolve", help="resolve and print an experiment")
    resolve.add_argument("--config", required=True)
    resolve.add_argument("--retrain", action="store_true")
    resolve.add_argument("--overwrite", action="store_true")
    validate = subparsers.add_parser("validate", help="check data and evaluator inputs without loading a model")
    validate.add_argument("--config", required=True)
    validate.add_argument("--config-only", action="store_true", help="skip dataset downloads and file checks")
    export = subparsers.add_parser('eval-config', help='generate an evaluation YAML from a saved training run; no model loading')
    export.add_argument('--from-output', required=True)
    export.add_argument('--out')
    export.add_argument('--overwrite', action='store_true')
    train = subparsers.add_parser("train", help="run the configured training engine")
    train.add_argument("--config", required=True)
    train.add_argument("--web-job", action="store_true", help=argparse.SUPPRESS)
    evaluate = subparsers.add_parser("evaluate", help="run a benchmark evaluator")
    evaluate.add_argument('--metrics', nargs='+', help='Metric names, space- or comma-separated; see unlearn metric')
    evaluate.add_argument('--forget-quality', action=argparse.BooleanOptionalAction, default=None, help='Opt in to TOFU Forget Quality using a matched retain-only reference')
    evaluate.add_argument("--config", help="reuse the experiment's benchmark and evaluation settings")
    evaluate.add_argument("--benchmark", "--task", dest="benchmark", choices=("tofu", "wmdp", "muse"))
    evaluate.add_argument("--role", choices=("forget", "retain"))
    evaluate.add_argument("--model", help="local model path or Hugging Face model ID")
    evaluate.add_argument("--output-root")
    evaluate.add_argument("--topics", default="bio,cyber")
    evaluate.add_argument("--tasks", default="mmlu")
    evaluate.add_argument("--runtime-dir")
    evaluate.add_argument("--runtime-source")
    evaluate.add_argument("--data-root", help="MUSE evaluation data root")
    evaluate.add_argument("--corpus", choices=("news", "books"))
    evaluate.add_argument("--split", help="TOFU forget01/05/10; MUSE forget/retain evaluation role")
    evaluate.add_argument("--reference-model", help="Retain-only retrained model; never the original full-data model")
    evaluate.add_argument("--reference-records", help="Previously computed matching reference artifact")
    evaluate.add_argument("--reference-cache")
    evaluate.add_argument("--allow-legacy-reference", action="store_true", help="Explicitly accept unverified legacy TOFU reference metadata")
    evaluate.add_argument("--reference-auc", type=float, help="MUSE reference AUC, only with a matching reference source")
    evaluate.add_argument("--reference-auc-source", help="Provenance and compatibility statement for a manual reference AUC")
    evaluate.add_argument("--reference-only", action="store_true", help="Prepare reference statistics without loading a target model")
    evaluate.add_argument("--tokenizer", help="Separate matching tokenizer path or Hub ID")
    evaluate.add_argument("--device")
    evaluate.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"))
    evaluate.add_argument("--out", help="Save JSON in addition to the terminal report")
    evaluate.add_argument("--format", choices=("markdown", "json"), default="markdown")
    evaluate.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.command == 'metric':
        from .evaluation.catalog import metric_help
        print(metric_help(args.benchmark))
        return 0

    if args.command == 'eval-config':
        from .evaluation.config_export import export_from_output
        path = export_from_output(args.from_output, args.out, overwrite=args.overwrite)
        print('Evaluation config saved to: ' + str(path))
        return 0

    if args.command == "validate":
        from .validation import validate_experiment

        spec = load_experiment(args.config, collision="overwrite")
        print(json.dumps(validate_experiment(spec, check_data=not args.config_only), indent=2))
        return 0

    if args.command == "evaluate":
        from .evaluation import EvaluationLayout, build_evaluator

        if args.config:
            from .evaluation import EvaluationOrchestrator
            from .validation import validate_experiment

            spec = load_experiment(args.config, collision="overwrite")
            if args.benchmark and args.benchmark != spec.raw["benchmark"]["name"]:
                parser.error("--task/--benchmark must match the training/evaluation config")
            if args.role:
                spec.raw["evaluation"]["roles"] = [args.role]
            if args.output_root:
                spec.raw["evaluation"]["root"] = args.output_root
            evaluation = spec.raw.setdefault("evaluation", {})
            if args.split:
                if spec.raw['benchmark']['name'] == 'tofu':
                    from .evaluation.config_export import set_tofu_split
                    try:set_tofu_split(spec.raw, args.split)
                    except ValueError as exc:parser.error(str(exc))
                elif spec.raw['benchmark']['name'] == 'muse' and args.split in {'forget','retain'}:
                    if args.role and args.role != args.split:parser.error('--split and --role conflict')
                    evaluation['roles'] = [args.split]
                else:parser.error('--split must be a TOFU forget split or a MUSE forget/retain role')
            if args.corpus:
                if spec.raw['benchmark']['name'] != 'muse':parser.error('--corpus is MUSE-only')
                original = (spec.raw['benchmark'].get('options') or {}).get('corpus', 'news')
                if args.corpus != original and not args.data_root:
                    parser.error('Changing the configured MUSE corpus requires --data-root for the matching evaluation data')
                spec.raw['benchmark'].setdefault('options', {})['corpus'] = args.corpus
                evaluation.setdefault('options', {})['corpus'] = args.corpus
            if args.data_root:
                if spec.raw['benchmark']['name'] != 'muse':parser.error('--data-root is MUSE-only')
                evaluation.setdefault('options', {})['data_root'] = str(Path(args.data_root).expanduser().resolve())
            if args.metrics:
                from .evaluation.catalog import metric_selection
                names = [name.strip() for chunk in args.metrics for name in chunk.split(',') if name.strip()]
                evaluation['metrics'] = metric_selection(spec.raw['benchmark']['name'], names, forget_quality=args.forget_quality)
            if args.forget_quality is not None:
                if spec.raw['benchmark']['name'] != 'tofu':parser.error('--forget-quality is TOFU-only')
                evaluation['forget_quality'] = args.forget_quality
                if evaluation.get('metrics') is not None:
                    from .evaluation.catalog import metric_selection
                    evaluation['metrics'] = metric_selection('tofu', evaluation['metrics'], forget_quality=args.forget_quality)
            reference = evaluation.setdefault("reference", {})
            for key, value in (("model", args.reference_model), ("records", args.reference_records), ("cache_dir", args.reference_cache)):
                if value:reference[key] = str(Path(value).expanduser().resolve()) if key != "model" or Path(value).exists() or value.startswith(("/", ".", "~")) else value
            if args.allow_legacy_reference:
                if spec.raw['benchmark']['name'] != 'tofu':parser.error('--allow-legacy-reference is TOFU-only')
                evaluation.setdefault('forget', {}).setdefault('options', {})['allow_legacy_reference'] = True
            if args.reference_auc is not None:
                if spec.raw['benchmark']['name'] != 'muse':parser.error('--reference-auc is MUSE-only')
                if not args.reference_auc_source:parser.error('--reference-auc requires --reference-auc-source')
                evaluation.setdefault('forget', {}).setdefault('options', {}).update(reference_auc=args.reference_auc, reference_auc_provenance=args.reference_auc_source)
            if args.reference_only:
                evaluation.update(reference_only=True, roles=["forget"])
            elif not args.model:
                args.model = spec.raw.get('output', {}).get('model_path')
                if not args.model:parser.error("--model is required unless the config records output.model_path or --reference-only is used")
            if args.tokenizer:evaluation['tokenizer'] = args.tokenizer
            if args.device:evaluation['device'] = args.device
            if args.dtype:evaluation['dtype'] = args.dtype
            if args.overwrite:evaluation['collision'] = 'overwrite'
            import sys
            from contextlib import redirect_stdout, nullcontext
            from .evaluation.api import EvaluationReport
            with redirect_stdout(sys.stderr) if args.format == 'json' else nullcontext():
                validate_experiment(spec, evaluation_only=True)
                results = EvaluationOrchestrator().run(spec, {"model_path": args.model} if args.model else None)
            report = EvaluationReport(spec.raw['benchmark']['name'], args.model or args.reference_model or 'reference', results)
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) if args.format == 'json' else report)
            if args.out:
                report.save(args.out)
                import sys
                print('Evaluation results saved to: ' + args.out, file=sys.stderr if args.format == 'json' else sys.stdout)
            return 0
        if not args.model:
            parser.error("--model is required")
        if args.metrics or args.forget_quality is not None:
            parser.error("Metric selection requires --config")
        if args.reference_only or args.reference_model or args.reference_records or args.reference_cache or args.out or args.allow_legacy_reference or args.reference_auc is not None:
            parser.error("Reference management and --out require --config")
        if not args.benchmark or not args.role:
            parser.error("evaluate requires --config or both --benchmark and --role")
        layout = EvaluationLayout(args.output_root or "outputs/evaluations")
        extra_parts = (args.corpus or "news",) if args.benchmark == "muse" else ()
        output_dir = layout.role_dir(args.benchmark, args.model, args.role, *extra_parts)
        evaluator_kwargs = {}
        if args.benchmark == "wmdp":
            evaluator_kwargs["topics"] = tuple(item for item in args.topics.split(",") if item)
            evaluator_kwargs["tasks"] = [item for item in args.tasks.split(",") if item]
        if args.benchmark == "muse":
            if args.data_root:
                evaluator_kwargs["data_root"] = args.data_root
            evaluator_kwargs["corpus"] = args.corpus or "news"
        if args.benchmark == "tofu" and args.split:
            evaluator_kwargs["split"] = args.split
        evaluator = build_evaluator(args.benchmark, args.role, **evaluator_kwargs)
        if not (args.benchmark == "wmdp" and args.role == "retain"):
            if args.benchmark != "wmdp":
                from .evaluation.model_loading import load_model

                if hasattr(evaluator, "validate_data"):
                    evaluator.validate_data()
                model, tokenizer = load_model(args.model, device=args.device, dtype=args.dtype or "auto", tokenizer_source=args.tokenizer)
                result = evaluator.evaluate(model, tokenizer, output_dir=output_dir, model_name=args.model)
                print(json.dumps(result.metrics, indent=2, ensure_ascii=False))
                return 0
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - environment dependent
                parser.error(f"WMDP forget evaluation requires model dependencies: {exc}")
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                torch_dtype="auto",
                device_map="auto" if torch.cuda.is_available() else None,
            )
            result = evaluator.evaluate(model, tokenizer, output_dir=output_dir, model_name=args.model)
        else:
            result = evaluator.evaluate(
                None,
                None,
                output_dir=output_dir,
                model_name=args.model,
                runtime_dir=args.runtime_dir,
                runtime_source=args.runtime_source,
            )
        print(json.dumps(result.metrics, indent=2, ensure_ascii=False))
        return 0

    if args.command == "train":
        from .progress import phase
        print(tr("msg.start.training.process.started"), flush=True)
        with phase("msg.initializing.training.dependencies"):
            from .engine import TorchTrainingEngine
            from .experiment import Experiment

        experiment = Experiment.from_yaml(
            args.config,
            engine=TorchTrainingEngine(),
        )
        from contextlib import nullcontext
        from .model_paths import shared_tokenizers
        with shared_tokenizers() if args.web_job else nullcontext():
            result = experiment.fit()
        import os
        if os.environ.get("UNLEARNING_ONLINE_PROGRESS") != "1":
            training_result = result.get("training", result)
            print("Training complete\nModel artifacts: " + str(training_result["model_path"]), flush=True)
            evaluation_path = Path(experiment.spec.output_dir) / "evaluation_config.yaml"
            if evaluation_path.is_file():
                print("Evaluation config: " + str(evaluation_path), flush=True)
        return 0

    if args.retrain and args.overwrite:
        parser.error("--retrain and --overwrite cannot be used together")
    collision = "retrain" if args.retrain else "overwrite" if args.overwrite else None
    spec = load_experiment(args.config, collision=collision)
    print(json.dumps(spec.raw, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
