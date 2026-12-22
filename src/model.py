import torch
import torch.nn as nn


class Net(nn.Module):
    """Многослойный перцептрон (MLP) для бинарной классификации сетевого трафика."""

    def __init__(self, input_dim: int, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=dropout_p)

        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=dropout_p)

        self.out = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход через сеть. Возвращает сырые логиты для 2 классов."""
        x = self.drop1(self.relu1(self.fc1(x)))
        x = self.drop2(self.relu2(self.fc2(x)))
        return self.out(x)
