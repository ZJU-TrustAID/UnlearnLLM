"""Run this file after selecting accessible model/data and GPUs below."""
from unlearning_toolkit import Unlearner
from unlearning_toolkit.losses import NPOLossConfig, CELossConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    with Unlearner(
        model='locuslab/tofu_ft_llama2-7b',
        benchmark={'name':'tofu','splits':{'forget':'forget05','retain':'retain95'},
                   'options':{'prompt_template':'auto'}},
        forget_loss=NPOLossConfig(beta=.1),
        retain_loss=CELossConfig(weight=1),
        learning_rate=2e-5,
        dtype='bfloat16',
        gpus=[],  # Inherit CUDA_VISIBLE_DEVICES; set a list to bind physical GPUs.
        output_dir='outputs/python_npo',
    ) as unlearner:
        result=unlearner.train(on_event=show_log)
        print(result)


if __name__=='__main__':
    main()
