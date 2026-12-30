import torch
from tensordict import TensorClass


class Experience(TensorClass):
    obs: torch.Tensor
    visits: torch.Tensor
    root_value: torch.Tensor
    outcome: torch.Tensor  # the reward at the end of the game of the player to move, set once the game is over
