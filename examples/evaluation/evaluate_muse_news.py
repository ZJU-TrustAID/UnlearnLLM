"""Evaluate a MUSE News run from the repository root."""
from unlearnllm.evaluation import MuseEvaluator


def main():
    evaluator = MuseEvaluator(
        config="outputs/muse_news_npo/evaluation_config.yaml",
    )
    report = evaluator.evaluate()
    print(report)
    report.save(path="outputs/muse_news_evaluation.json")


if __name__ == "__main__":
    main()
