"""Run from the toolkit root: python examples/methods/train_rmu.py"""
from pathlib import Path
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import RMULossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Common model/data/training settings come from the adjacent YAML.
    # Edit these loss objects to override the entire corresponding YAML group.
    with Unlearner(
        config=Path(__file__).with_name('rmu.yaml'),
        forget_loss=RMULossConfig(layers=[5, 6, 7], steering_coeff=1.0, weight=1.0, retain_weight=1.0),
        output_dir='outputs/python_rmu',
    ) as unlearner:
        result = unlearner.train(on_event=show_log)
        print(result)


if __name__ == '__main__':
    main()
