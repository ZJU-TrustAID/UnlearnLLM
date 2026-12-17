from pathlib import Path

from unlearnllm import Config, Unlearner


def show_log(event):
    print(event["line"], flush=True)


def main():
    config = Config(
        yaml_path=Path(__file__).with_name("train_npo.yaml"),
        forget_loss={
            "beta": 0.2,
        },
        output_dir="outputs/python_npo",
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
