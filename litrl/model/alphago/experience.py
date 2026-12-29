import torch
from tensordict import TensorClass


class Experience(TensorClass):
    obs: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    visits: torch.Tensor
    root_value: torch.Tensor
    next_obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
