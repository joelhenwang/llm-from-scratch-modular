from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info


class TokenShardDataset(IterableDataset):
    def __init__(
        self,
        seq_len: int = 1024,
        shard_root: str | None = None,
        shard_paths: list[str] | list[Path] | None = None,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = False,
        seed: int = 42,
        drop_last: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.shuffle_shards = shuffle_shards
        self.shuffle_within_shard = shuffle_within_shard
        self.seed = seed
        self.drop_last = drop_last

        if shard_paths is not None:
            self.shards = sorted([Path(p) for p in shard_paths])
        elif shard_root is not None:
            self.shards = sorted(Path(shard_root).rglob("tokens_*.npy"))
        else:
            raise ValueError("Provide either shard_root or shard_paths")

        if not self.shards:
            raise FileNotFoundError("No token shards found")

    def _get_worker_shards(self):
        shards = list(self.shards)

        if self.shuffle_shards:
            rng = random.Random(self.seed)
            rng.shuffle(shards)

        worker_info = get_worker_info()
        if worker_info is None:
            return shards

        return shards[worker_info.id :: worker_info.num_workers]

    def __iter__(self):
        shards = self._get_worker_shards()

        for shard_path in shards:
            arr = np.load(shard_path, mmap_mode="r")
            max_start = len(arr) - (self.seq_len + 1)
            if max_start < 0:
                continue

            if self.shuffle_within_shard:
                starts = np.arange(0, max_start + 1, self.seq_len)
                rng = np.random.default_rng(self.seed)
                rng.shuffle(starts)
            else:
                starts = range(0, max_start + 1, self.seq_len)

            for start in starts:
                chunk = arr[start : start + self.seq_len + 1].astype(np.int64)

                if len(chunk) < self.seq_len + 1:
                    if self.drop_last:
                        continue
                    break

                yield {
                    "input_ids": torch.from_numpy(chunk[:-1]),
                    "labels": torch.from_numpy(chunk[1:]),
                }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "labels": torch.stack([x["labels"] for x in batch]),
    }


def create_dataloader(
    seq_len: int = 1024,
    batch_size: int = 8,
    num_workers: int = 4,
    shard_root: str | None = None,
    shard_paths: list[str] | list[Path] | None = None,
    shuffle_shards: bool = True,
    shuffle_within_shard: bool = False,
    seed: int = 42,
):
    ds = TokenShardDataset(
        seq_len=seq_len,
        shard_root=shard_root,
        shard_paths=shard_paths,
        shuffle_shards=shuffle_shards,
        shuffle_within_shard=shuffle_within_shard,
        seed=seed,
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )


def split_shards_train_val(
    shard_root: str,
    train_ratio: float = 0.8,
    seed: int = 42,
):
    shard_paths = sorted(Path(shard_root).rglob("tokens_*.npy"))
    if not shard_paths:
        raise FileNotFoundError(f"No token shards found in {shard_root}")

    rng = random.Random(seed)
    rng.shuffle(shard_paths)

    split_idx = max(1, int(len(shard_paths) * train_ratio))

    train_shards = shard_paths[:split_idx]
    val_shards = shard_paths[split_idx:]

    if not val_shards:
        raise ValueError(
            "Validation split is empty. You need more shards or a different train_ratio."
        )

    return train_shards, val_shards


def create_train_val_dataloaders(
    shard_root: str,
    seq_len: int = 1024,
    batch_size: int = 8,
    num_workers: int = 4,
    train_ratio: float = 0.8,
    seed: int = 42,
):
    train_shards, val_shards = split_shards_train_val(
        shard_root=shard_root,
        train_ratio=train_ratio,
        seed=seed,
    )

    train_loader = create_dataloader(
        seq_len=seq_len,
        batch_size=batch_size,
        num_workers=num_workers,
        shard_paths=train_shards,
        shuffle_shards=True,
        shuffle_within_shard=False,
        seed=seed,
    )

    val_loader = create_dataloader(
        seq_len=seq_len,
        batch_size=batch_size,
        num_workers=max(1, num_workers // 2),
        shard_paths=val_shards,
        shuffle_shards=False,
        shuffle_within_shard=False,
        seed=seed,
    )

    return train_loader, val_loader, train_shards, val_shards
