import json
from pathlib import Path

from unlearning_toolkit.evaluation import EvaluationLayout, EvaluationResult, safe_model_name


def test_evaluation_layout_uses_benchmark_model_role(tmp_path):
    layout = EvaluationLayout(tmp_path)
    directory = layout.role_dir("wmdp", "/data2/fc/model/tofu", "retain", "mmlu")

    assert directory == tmp_path / "wmdp" / "model--tofu" / "retain" / "mmlu"


def test_evaluation_result_writes_metrics(tmp_path):
    result = EvaluationResult(
        benchmark="tofu",
        model_name="model",
        role="forget",
        metrics={"rouge": 0.2},
        metadata={"split": "forget05"},
    )
    path = result.save(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["benchmark"] == "tofu"
    assert payload["metrics"]["rouge"] == 0.2


def test_model_name_slug_is_stable():
    assert safe_model_name("locuslab/tofu_ft_llama2-7b") == "locuslab--tofu_ft_llama2-7b"
