"""Run from the toolkit root: python examples/methods/train_dpo.py"""
from pathlib import Path
from unlearnllm import Unlearner
from unlearnllm.losses import DPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    unlearner = Unlearner(
        config=Path(__file__).with_name('dpo.yaml'),
        forget_loss=DPOLossConfig(beta=0.1, chosen_path=str(Path(__file__).resolve().parents[1] / 'data/refusals.jsonl'), weight=1.0),
        retain_loss=CELossConfig(weight=1.0),
        output_dir='outputs/python_dpo',
    )

    try:
        result = unlearner.train(on_event=show_log)
        print(result)
    finally:
        unlearner.close()


if __name__ == '__main__':
    main()
