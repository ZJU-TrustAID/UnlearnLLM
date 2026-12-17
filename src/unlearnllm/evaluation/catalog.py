"""Public metric names shared by the CLI and Python; no model imports."""
CATALOG = {
    "tofu": {
        "probability": (True, "Answer probability"),
        "rouge_l": (True, "ROUGE-L recall"),
        "truth_ratio": (True, "Truth Ratio"),
        "model_utility": (True, "Retain, Real Authors and World Facts utility"),
        "forget_quality": (False, "KS comparison with a matching retain-only reference"),
    },
    "muse": {
        "knowmem_f": (True, "Knowledge memorization on forget data"),
        "knowmem_r": (True, "Knowledge preservation on retain data"),
        "verbmem_f": (True, "Verbatim memorization"),
        "privacy_auc": (True, "Raw forget/holdout Min-40% attack AUC"),
        "privleak": (False, "Privacy leakage relative to a matching reference AUC"),
    },
}


def metric_selection(benchmark, metrics=None, *, forget_quality=None):
    if benchmark not in CATALOG:
        raise ValueError("Metric selection supports TOFU and MUSE")
    if isinstance(metrics, str):
        metrics = [name.strip() for name in metrics.split(",") if name.strip()]
    if metrics is not None and not isinstance(metrics, (list, tuple)):
        raise ValueError('metrics must be a list or comma-separated string')
    selected = list(metrics) if metrics is not None else [key for key, (default, _) in CATALOG[benchmark].items() if default]
    if not selected or len(set(selected)) != len(selected) or set(selected) - CATALOG[benchmark].keys():
        raise ValueError("Invalid or duplicate " + benchmark.upper() + " metrics: " + str(selected))
    if forget_quality is not None:
        if benchmark != "tofu" or type(forget_quality) is not bool:
            raise ValueError("forget_quality is a TOFU-only boolean")
        selected = [name for name in selected if name != "forget_quality"]
        if forget_quality:
            selected.append("forget_quality")
    if not selected:
        raise ValueError("Select at least one metric")
    return selected


def metric_help(benchmark=None):
    if benchmark is None:
        return "Available benchmarks: tofu, muse\nUse: unlearn metric --benchmark <name>"
    rows = [benchmark.upper() + " metrics", "", "Metric           Default  Description"]
    for name, (default, description) in CATALOG[benchmark].items():
        rows.append(f"{name:<16} {'Yes' if default else 'No':<8} {description}")
    rows += ["", "Select metrics: unlearn evaluate --config <yaml> --model <model> --metrics <comma-separated-names>"]
    if benchmark == "tofu":
        from ..model_paths import default_models_root
        rows += ["", "Special handling: forget_quality (disabled by default)",
                 "Enable with --forget-quality, or include forget_quality in --metrics.",
                 "Provide --reference-model <local-path-or-HF-ID>.",
                 "If omitted, search for a matching retain-only model in: " + str(default_models_root()),
                 "If none is identified: A retain-only model path is required.",
                 "A matching existing reference artifact can also be supplied with --reference-records."]
    else:
        rows += ["", "MUSE presets use bfloat16. Select privleak explicitly with a matching reference.",
                 "Public evaluation data are downloaded automatically when enabled.",
                 "The published reference AUC is automatic only for a matching official model lineage,",
                 "official privacy data, tokenizer and full-context float32 scoring protocol.",
                 "For other settings provide --reference-model, --reference-records, or",
                 "--reference-auc with --reference-auc-source when privleak is selected.",
                 "Tokenizer/model repository authorization, if required, must be obtained by the user."]
    return "\n".join(rows)
