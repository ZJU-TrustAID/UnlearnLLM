"""Run from the toolkit root: python examples/methods/train_me.py"""
from pathlib import Path
from unlearnllm import Unlearner
from unlearnllm.losses import MELossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    unlearner = Unlearner(
        config=Path(__file__).with_name('me.yaml'),
        forget_loss=MELossConfig(weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_me',
    )

    try:
        result = unlearner.train(on_event=show_log)
        print(result)
    finally:
        unlearner.close()


if __name__ == '__main__':
    main()
