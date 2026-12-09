import torch
import torch.nn as nn


class IDSModel(nn.Module):

    def __init__(self, input_size=66, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def create_model(input_size=66, num_classes=3):
    return IDSModel(input_size, num_classes)


def clone_state_dict(state_dict):
    return {
        name: tensor.detach().clone()
        for name, tensor in state_dict.items()
    }


def create_zero_control(model):
    return {
        name: torch.zeros_like(parameter.data)
        for name, parameter in model.named_parameters()
    }
