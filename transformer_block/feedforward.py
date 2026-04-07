import torch
import torch.nn as nn
from .gelu import GELU
from .swiglu import SwiGLU


class FeedForward(nn.Module):
    def __init__(
        self, embedding_dim: int, expansion_factor: int = 4, activation: str = "gelu"
    ):
        super().__init__()
        self.d_in = embedding_dim
        self.d_out = embedding_dim
        self.expanded_dim = embedding_dim * expansion_factor

        activation_module = None
        if activation == "gelu":
            activation_module = GELU()
        elif activation == "swiglu":
            activation_module = SwiGLU(self.expanded_dim, self.expanded_dim)
        else:
            raise ValueError("Unsupported activation function")

        self.layers = nn.Sequential(
            nn.Linear(self.d_in, self.expanded_dim),
            activation_module,
            nn.Linear(self.expanded_dim, self.d_out),
        )

    def forward(self, x):
        return self.layers(x)
