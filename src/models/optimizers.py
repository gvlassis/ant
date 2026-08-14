import torch
from math import sqrt

# The row-L2 Scion recipe used for the tied embedding/head.
class ScionRow(torch.optim.Optimizer):
    def __init__(self, params, lr=1, momentum=0.1, weight_decay=0, eps=1e-8):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "eps": eps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None: continue
                if parameter.grad.is_sparse: raise RuntimeError("ScionRow does not support sparse gradients")

                state = self.state[parameter]
                if "d" not in state: state["d"] = torch.zeros_like(parameter)
                d = state["d"]
                d.lerp_(parameter.grad, group["momentum"])

                denominator = sqrt(d.shape[-1])*d.norm(dim=-1, keepdim=True) + group["eps"]
                # d is momentum state; normalizing it in place changes the algorithm.
                update = d/denominator

                parameter.mul_(1-group["lr"]*group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])

        return loss
