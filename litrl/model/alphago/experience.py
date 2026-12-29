import torch
from tensordict import tensorclass


@tensorclass
class Experience:
    obs: torch.Tensor
    visits: torch.Tensor
    root_value: torch.Tensor
