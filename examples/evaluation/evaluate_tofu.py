"""Evaluate a TOFU run from the repository root."""
from unlearnllm.evaluation import TofuEvaluator


def main():
    evaluator = TofuEvaluator(
        config="outputs/tofu_npo/evaluation_config.yaml",
    )
    report = evaluator.evaluate()
    print(report)
    report.save(path="outputs/tofu_evaluation.json")


if __name__ == "__main__":
    main()
