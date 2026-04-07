from typing_extensions import Self

import torch
import torch.nn as nn

from .layer_norm import LayerNorm
from .mha import MultiHeadAttention
from .feedforward import FeedForward


class TranformerConfig:
    def __init__(
        self,
        embedding_dim: int,
        context_length: int,
        num_heads: int,
        drop_rate: float,
        qkv_bias: bool = False,
        activation: str = "gelu",
    ):
        self.embedding_dim = embedding_dim
        self.context_length = context_length
        self.num_heads = num_heads
        self.drop_rate = drop_rate
        self.qkv_bias = qkv_bias
        self.activation = activation


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TranformerConfig):
        super().__init__()
        self.mha = MultiHeadAttention(
            d_in=cfg.embedding_dim,
            d_out=cfg.embedding_dim,
            context_length=cfg.context_length,
            dropout=cfg.drop_rate,
            num_heads=cfg.num_heads,
            qkv_bias=cfg.qkv_bias,
        )
        self.ffn = FeedForward(cfg.embedding_dim, activation=cfg.activation)
        self.norm1 = LayerNorm(cfg.embedding_dim)
        self.norm2 = LayerNorm(cfg.embedding_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)

    def forward(self, x):
        shorcut = x
        x = self.norm1(x)
        x = self.mha(x)
        x = self.dropout(x)
        x = x + shorcut

        shorcut = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        x = x + shorcut

        return x
