import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(
        self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False
    ) -> None:
        super().__init__()

        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, seq_len, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(batch, seq_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        values = values.view(batch, seq_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )

        dropout_p = self.dropout.p if self.training else 0.0
        context_vec = F.scaled_dot_product_attention(
            queries, keys, values,
            dropout_p=dropout_p,
            is_causal=True,
        )

        context_vec = (
            context_vec.transpose(1, 2).contiguous().reshape(batch, seq_len, self.d_out)
        )
        output = self.out_proj(context_vec)

        return output
