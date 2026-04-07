#!/usr/bin/env python3
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken


def write_shard(worker_dir: Path, shard_idx: int, token_buffer: list[int]) -> dict:
    arr = np.asarray(token_buffer, dtype=np.uint16)
    out_path = worker_dir / f"tokens_{shard_idx:06d}.npy"
    np.save(out_path, arr)
    return {
        "shard": str(out_path),
        "num_tokens": int(arr.shape[0]),
        "dtype": str(arr.dtype),
    }


def tokenize_one_parquet(
    parquet_path_str: str,
    parquet_root_str: str,
    output_root_str: str,
    worker_id: int,
    tokenizer_name: str,
    text_column: str,
    shard_size_tokens: int,
    add_eos: bool,
    eos_token_id: int,
    overwrite: bool,
    arrow_cpu_count: Optional[int],
) -> dict:
    parquet_path = Path(parquet_path_str)
    parquet_root = Path(parquet_root_str)
    output_root = Path(output_root_str)

    if arrow_cpu_count is not None:
        pa.set_cpu_count(max(1, arrow_cpu_count))

    enc = tiktoken.get_encoding(tokenizer_name)

    rel = parquet_path.relative_to(parquet_root)
    worker_dir = output_root / f"worker_{worker_id:03d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    done_marker = worker_dir / (str(rel).replace("/", "__") + ".done.json")
    if done_marker.exists() and not overwrite:
        return {
            "status": "skipped",
            "input": str(parquet_path),
            "worker_dir": str(worker_dir),
        }

    table = pq.read_table(
        parquet_path,
        columns=[text_column],
        use_threads=True,
    )
    col = table[text_column]

    token_buffer: list[int] = []
    shard_idx = 0
    manifest = []
    total_texts = 0
    total_tokens = 0

    # find next shard idx if overwriting is off and folder already has shards
    existing = sorted(worker_dir.glob("tokens_*.npy"))
    if existing:
        try:
            shard_idx = max(int(p.stem.split("_")[1]) for p in existing) + 1
        except Exception:
            shard_idx = len(existing)

    for value in col.to_pylist():
        if not isinstance(value, str) or not value:
            continue

        total_texts += 1
        ids = enc.encode_ordinary(value)
        token_buffer.extend(ids)
        total_tokens += len(ids)

        if add_eos:
            token_buffer.append(eos_token_id)
            total_tokens += 1

        while len(token_buffer) >= shard_size_tokens:
            current = token_buffer[:shard_size_tokens]
            token_buffer = token_buffer[shard_size_tokens:]
            manifest.append(write_shard(worker_dir, shard_idx, current))
            shard_idx += 1

    if token_buffer:
        manifest.append(write_shard(worker_dir, shard_idx, token_buffer))
        shard_idx += 1

    done = {
        "input": str(parquet_path),
        "relative_path": str(rel),
        "worker_id": worker_id,
        "num_texts": total_texts,
        "num_tokens": total_tokens,
        "num_shards_written": len(manifest),
        "tokenizer_name": tokenizer_name,
        "text_column": text_column,
        "add_eos": add_eos,
        "eos_token_id": eos_token_id,
        "shards": manifest,
    }
    done_marker.write_text(json.dumps(done, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "input": str(parquet_path),
        "worker_dir": str(worker_dir),
        "num_texts": total_texts,
        "num_tokens": total_tokens,
        "num_shards_written": len(manifest),
        "done_marker": str(done_marker),
    }


def merge_manifests(output_root: Path):
    merged = {
        "workers": [],
        "all_shards": [],
        "total_tokens": 0,
        "total_texts": 0,
        "total_shards": 0,
    }

    for done_path in sorted(output_root.rglob("*.done.json")):
        data = json.loads(done_path.read_text(encoding="utf-8"))
        merged["workers"].append(data)
        merged["all_shards"].extend(data.get("shards", []))
        merged["total_tokens"] += data.get("num_tokens", 0)
        merged["total_texts"] += data.get("num_texts", 0)
        merged["total_shards"] += data.get("num_shards_written", 0)

    out_path = output_root / "manifest.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Merged manifest -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-root", type=str, required=True)
    ap.add_argument("--output-root", type=str, required=True)
    ap.add_argument("--tokenizer-name", type=str, default="gpt2")
    ap.add_argument("--text-column", type=str, default="text")
    ap.add_argument("--shard-size-tokens", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    ap.add_argument("--arrow-cpu-count", type=int, default=1)
    ap.add_argument("--add-eos", action="store_true")
    ap.add_argument("--eos-token-id", type=int, default=50256)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    parquet_root = Path(args.parquet_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(parquet_root.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {parquet_root}")

    print(f"Found {len(parquet_files)} parquet files")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = []
        for idx, path in enumerate(parquet_files):
            worker_id = idx % args.workers
            futures.append(
                ex.submit(
                    tokenize_one_parquet,
                    str(path),
                    str(parquet_root),
                    str(output_root),
                    worker_id,
                    args.tokenizer_name,
                    args.text_column,
                    args.shard_size_tokens,
                    args.add_eos,
                    args.eos_token_id,
                    args.overwrite,
                    args.arrow_cpu_count,
                )
            )

        for i, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results.append(res)
            if res["status"] == "ok":
                print(
                    f"[{i}/{len(parquet_files)}] OK      {res['input']} "
                    f"texts={res['num_texts']:,} tokens={res['num_tokens']:,} shards={res['num_shards_written']}"
                )
            else:
                print(f"[{i}/{len(parquet_files)}] SKIP    {res['input']}")

    merge_manifests(output_root)

    ok = sum(r["status"] == "ok" for r in results)
    skipped = sum(r["status"] == "skipped" for r in results)
    print()
    print(f"Done. ok={ok}, skipped={skipped}")


if __name__ == "__main__":
    main()
