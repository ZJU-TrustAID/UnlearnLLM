import torch
from unlearning_toolkit import (
    LossContext, LossRequirements, LossResult, LossSpec,
    ObjectiveSpec, build_objective, register_loss,
)

class ScaledGA:
    name = "scaled_ga"
    scope = "forget"
    requirements = LossRequirements(frozenset({"forget_ce"}))

    def __init__(self, config):
        self.scale = float(config.get("params", {}).get("scale", 0.5))

    def compute(self, context):
        return LossResult(-self.scale * context.require("forget_ce"))

register_loss("scaled_ga", ScaledGA)
objective = build_objective(ObjectiveSpec(
    forget=(LossSpec("scaled_ga", params={"scale": 0.5}),),
))
ce = torch.tensor(1.5, requires_grad=True)
result = objective.compute(LossContext({"forget_ce": ce}))
result.value.backward()
print(result.value.item())  # -0.75
print(ce.grad.item())       # -0.5
