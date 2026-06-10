from __future__ import annotations

import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, input_size: int, action_count: int, hidden_size: int = 64):
        super().__init__()
        self.input_size = input_size
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def set_action_bias(self, bias: torch.Tensor) -> None:
        with torch.no_grad():
            self.net[-1].bias.copy_(bias)


class DuelingMLPPolicy(nn.Module):
    def __init__(self, input_size: int, action_count: int, hidden_size: int = 128):
        super().__init__()
        self.input_size = input_size
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.features = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def set_action_bias(self, bias: torch.Tensor) -> None:
        with torch.no_grad():
            self.advantage[-1].bias.copy_(bias)


def genome_size(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def load_genome(model: nn.Module, genome: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            parameter.copy_(genome[offset : offset + count].view_as(parameter))
            offset += count


def model_to_genome(model: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().flatten().cpu() for parameter in model.parameters()])
