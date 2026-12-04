import torch.nn as nn
from neuralop.models import FNO

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class MLPBaseline(nn.Module):
    def __init__(self, resolution=32, hidden_dim=128, num_layers=2, dropout=0.0):
        super().__init__()
        in_out_dim = resolution * resolution
        layers = [nn.Flatten()]
        curr_dim = in_out_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            curr_dim = hidden_dim
        layers.append(nn.Linear(curr_dim, in_out_dim))
        layers.append(nn.Unflatten(1, (1, resolution, resolution)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def build_fno(n_modes=12, hidden_channels=32, n_layers=4, dropout=0.0):
    return FNO(
        n_modes=(n_modes, n_modes),
        in_channels=1,
        out_channels=1,
        hidden_channels=hidden_channels,
        n_layers=n_layers,
        channel_mlp_dropout=dropout
    )