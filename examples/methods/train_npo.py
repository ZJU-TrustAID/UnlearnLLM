"""Run from the toolkit root: python examples/methods/train_npo.py"""
from pathlib import Path
from unlearnllm import Unlearner
from unlearnllm.losses import NPOLossConfig, KLLossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    unlearner = Unlearner(
        config=Path(__file__).with_name('npo.yaml'),
        forget_loss=NPOLossConfig(beta=0.1, weight=1.0),
        retain_loss=KLLossConfig(temperature=1.0, weight=1.0),
        output_dir='outputs/python_npo',
    )

    try:
        result = unlearner.train(on_event=show_log)
        print(result)
    finally:
        unlearner.close()


if __name__ == '__main__':
    main()
