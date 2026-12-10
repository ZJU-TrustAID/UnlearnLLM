"""Run from the toolkit root: python examples/methods/train_idk.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import IDKLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('idk.yaml'),
        forget_loss=IDKLossConfig(refusal_path=str(Path(__file__).resolve().parents[1] / 'data/refusals.jsonl'), weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_idk',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
