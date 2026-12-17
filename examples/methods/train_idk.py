from pathlib import Path

from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


def main():
    config = Config(
        yaml_path=Path(__file__).with_name("idk.yaml"),
        forget_loss={
            "weight": 1.0,
        },
        retain_loss={
            "weight": 1.0,
        },
        training={
            "learning_rate": 2e-5,
            "epochs": 1,
        },
        output_dir="outputs/python_idk",
    )
    unlearner = Unlearner(config=config)
    try:
        result = unlearner.train(on_event=show_log)
        print(result.model_path)
        return result
    finally:
        unlearner.close()


if __name__ == "__main__":
    main()
