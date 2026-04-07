import torch
import torch.nn as nn


class SwiGLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.W1 = nn.Linear(d_in, d_out)
        self.W2 = nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.W1(x) * torch.sigmoid(self.W2(x))
