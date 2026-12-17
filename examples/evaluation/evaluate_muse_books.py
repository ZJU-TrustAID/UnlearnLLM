"""Evaluate a MUSE Books run from the repository root."""
from unlearnllm.evaluation import MuseEvaluator


def main():
    evaluator = MuseEvaluator(
        config="outputs/muse_books_npo/evaluation_config.yaml",
    )
    report = evaluator.evaluate()
    print(report)
    report.save(path="outputs/muse_books_evaluation.json")


if __name__ == "__main__":
    main()
