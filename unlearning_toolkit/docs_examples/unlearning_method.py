from unlearning_toolkit import (
    LossSpec, MethodDefinition, ObjectiveSpec,
    load_yaml, register_method, resolve_experiment,
)

register_method("my_ga", MethodDefinition(
    name="my_ga",
    backend="supervised_lm",
    default_objective=ObjectiveSpec(
        forget=(LossSpec("ga", weight=0.5),),
        retain=(LossSpec("ce", weight=1.0),),
    ),
    default_update_mode="full",
))
config = load_yaml("configs/experiments/tofu_npo.yaml")
config["method"] = {"name": "my_ga"}
config["update"] = {"mode": "full"}
spec = resolve_experiment(config)
print(spec.method.name)  # my_ga
print(spec.objective.as_dict())
# 自定义注册模块必须显式 import，YAML plugins.modules 当前不会自动导入。
