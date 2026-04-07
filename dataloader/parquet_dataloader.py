import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader


class TokenChunkDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return self.chunks[idx]


def collate_fn(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "labels": torch.stack([x["labels"] for x in batch]),
    }


def load_parquet_texts(data_dir):
    """Recursively load the 'text' column from all parquet files under data_dir."""
    parquet_files = sorted(Path(data_dir).rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    texts = []
    for pf in parquet_files:
        table = pq.read_table(pf, columns=["text"])
        for val in table.column("text"):
            v = val.as_py()
            if v is not None and isinstance(v, str) and v.strip():
                texts.append(v)

    print(f"Loaded {len(texts)} text rows from {len(parquet_files)} parquet files")
    return texts


def tokenize_and_pack(texts, seq_len, tokenizer_name="gpt2"):
    """Tokenize all texts and pack into fixed-length chunks for LM training."""
    enc = tiktoken.get_encoding(tokenizer_name)

    chunks = []
    buffer = []

    for text in texts:
        buffer.extend(enc.encode_ordinary(text))

        while len(buffer) >= seq_len + 1:
            chunk = buffer[: seq_len + 1]
            buffer = buffer[seq_len:]
            chunks.append(
                {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }
            )

    print(f"Packed {len(texts)} texts into {len(chunks)} chunks (seq_len={seq_len})")
    return chunks


def create_epoch_dataloaders(
    all_chunks, batch_size, train_ratio=0.8, seed=42, num_workers=0
):
    """Shuffle all chunks, split train/val, and return DataLoaders.

    Call this once per epoch with a different seed to get a fresh split.
    """
    chunks = list(all_chunks)
    rng = random.Random(seed)
    rng.shuffle(chunks)

    split_idx = max(1, int(len(chunks) * train_ratio))
    train_chunks = chunks[:split_idx]
    val_chunks = chunks[split_idx:]

    train_loader = DataLoader(
        TokenChunkDataset(train_chunks),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TokenChunkDataset(val_chunks),
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, num_workers - 1),
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(
        f"  Split: {len(train_chunks)} train | {len(val_chunks)} val chunks "
        f"(seed={seed})"
    )
    return train_loader, val_loader
