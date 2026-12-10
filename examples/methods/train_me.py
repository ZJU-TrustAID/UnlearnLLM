"""Run from the toolkit root: python examples/methods/train_me.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import MELossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('me.yaml'),
        forget_loss=MELossConfig(weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_me',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
