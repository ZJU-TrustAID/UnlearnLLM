"""Run from the toolkit root: python examples/methods/train_simnpo.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import SimNPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('simnpo.yaml'),
        forget_loss=SimNPOLossConfig(beta=0.1, gamma=0.0, weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_simnpo',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
