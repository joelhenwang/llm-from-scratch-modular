import torch
import torch.nn as nn

from transformer_block.transformer import TransformerBlock, TranformerConfig


class GPTConfig:
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        drop_rate: float,
        qkv_bias: bool = False,
        activation: str = "gelu",
    ):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.drop_rate = drop_rate
        self.qkv_bias = qkv_bias
        self.activation = activation


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.embedding_dim)
        self.dropout_embedding = nn.Dropout(cfg.drop_rate)

        transformer_cfg = TranformerConfig(
            embedding_dim=cfg.embedding_dim,
            context_length=cfg.max_seq_len,
            num_heads=cfg.num_heads,
            drop_rate=cfg.drop_rate,
            qkv_bias=cfg.qkv_bias,
            activation=cfg.activation,
        )

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(transformer_cfg) for _ in range(cfg.num_layers)]
        )

        self.final_norm = nn.LayerNorm(cfg.embedding_dim)
        self.output_projection = nn.Linear(
            cfg.embedding_dim, cfg.vocab_size, bias=False
        )

    def forward(self, input_idx):
        batch_size, seq_len = input_idx.shape
        device = input_idx.device

        token_emb = self.token_embedding(input_idx)
        position_ids = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        )
        pos_emb = self.position_embedding(position_ids)

        x = self.dropout_embedding(token_emb + pos_emb)

        x = self.transformer_blocks(x)

        x = self.final_norm(x)
        logits = self.output_projection(x)

        return logits
