import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional, Iterable

import pyarrow.parquet as pq
import zstandard as zstd
import tiktoken
import orjson


def iter_jsonl_zst_lines(path: Path, read_size: int = 1 << 20) -> Iterable[bytes]:
    """
    Yield raw decompressed lines from a .jsonl.zst file as bytes.
    Keeps memory usage low and avoids unnecessary text wrapping overhead.
    """
    dctx = zstd.ZstdDecompressor()

    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            pending = b""

            while True:
                chunk = reader.read(read_size)
                if not chunk:
                    break

                pending += chunk
                *lines, pending = pending.split(b"\n")

                for line in lines:
                    if line:
                        yield line

            if pending:
                yield pending


def count_file_tokens(
    path_str: str,
    text_key: str = "text",
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    batch_size: int = 2048,
    tokenizer_threads: int = 8,
) -> dict:
    """
    Count exact GPT-2 tokens in one .jsonl.zst file.
    Intended to run inside a worker process.
    """
    path = Path(path_str)
    enc = tiktoken.get_encoding("gpt2")

    docs = 0
    tokens = 0
    texts = []

    key = text_key

    def flush_batch():
        nonlocal texts, tokens
        if not texts:
            return
        encoded = enc.encode_ordinary_batch(texts, num_threads=tokenizer_threads)
        tokens += sum(len(x) for x in encoded)
        texts = []

    for raw_line in iter_jsonl_zst_lines(path):
        try:
            obj = orjson.loads(raw_line)
        except orjson.JSONDecodeError:
            continue

        text = obj.get(key)
        if not text or not isinstance(text, str):
            continue

        texts.append(text)
        docs += 1

        if len(texts) >= batch_size:
            flush_batch()

    flush_batch()

    extra = 0
    if bos_token_id is not None:
        extra += docs
    if eos_token_id is not None:
        extra += docs

    tokens += extra

    return {
        "file": str(path),
        "docs": docs,
        "tokens": tokens,
    }


def count_parquet_file_tokens(
    path_str: str,
    text_key: str = "text",
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    batch_size: int = 2048,
    tokenizer_threads: int = 8,
) -> dict:
    """
    Count exact GPT-2 tokens in one .parquet file.
    Reads row-group-by-row-group to keep memory low.
    """
    path = Path(path_str)
    enc = tiktoken.get_encoding("gpt2")

    docs = 0
    tokens = 0
    texts = []

    def flush_batch():
        nonlocal texts, tokens
        if not texts:
            return
        encoded = enc.encode_ordinary_batch(texts, num_threads=tokenizer_threads)
        tokens += sum(len(x) for x in encoded)
        texts = []

    pf = pq.ParquetFile(path)
    for rg_idx in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=[text_key])
        for val in table.column(text_key).to_pylist():
            if not val or not isinstance(val, str):
                continue
            texts.append(val)
            docs += 1

            if len(texts) >= batch_size:
                flush_batch()

    flush_batch()

    extra = 0
    if bos_token_id is not None:
        extra += docs
    if eos_token_id is not None:
        extra += docs

    tokens += extra

    return {
        "file": str(path),
        "docs": docs,
        "tokens": tokens,
    }


_FILE_TYPE_GLOB = {
    "jsonl.zst": "*.jsonl.zst",
    "parquet": "*.parquet",
}

_FILE_TYPE_COUNTER = {
    "jsonl.zst": count_file_tokens,
    "parquet": count_parquet_file_tokens,
}


def estimate_tokens_in_dataset(
    root_dir: str,
    text_key: str = "text",
    file_type: str = "jsonl.zst",
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    max_workers: Optional[int] = None,
    batch_size: int = 2048,
    tokenizer_threads: int = 8,
    show_progress: bool = True,
):
    root = Path(root_dir)
    pattern = _FILE_TYPE_GLOB[file_type]
    counter = _FILE_TYPE_COUNTER[file_type]

    files = sorted(root.rglob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} found under {root_dir!r}"
        )

    if max_workers is None:
        max_workers = max(1, min(len(files), os.cpu_count() or 1))

    total_tokens = 0
    total_docs = 0
    per_file = []

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(
                counter,
                str(path),
                text_key,
                bos_token_id,
                eos_token_id,
                batch_size,
                tokenizer_threads,
            )
            for path in files
        ]

        done_count = 0
        for fut in as_completed(futures):
            result = fut.result()
            per_file.append(result)
            total_tokens += result["tokens"]
            total_docs += result["docs"]
            done_count += 1

            if show_progress:
                print(
                    f"[{done_count}/{len(files)}] "
                    f"{Path(result['file']).name} | "
                    f"docs={result['docs']:,} | "
                    f"tokens={result['tokens']:,} | "
                    f"running_total={total_tokens:,}"
                )

    per_file.sort(key=lambda x: x["file"])

    return {
        "root_dir": str(root),
        "file_type": file_type,
        "num_files": len(files),
        "num_docs": total_docs,
        "total_tokens": total_tokens,
        "avg_tokens_per_doc": (total_tokens / total_docs) if total_docs else 0.0,
        "per_file": per_file,
    }


# Backward-compatible alias
estimate_tokens_in_jsonl_zst_dataset_fast = estimate_tokens_in_dataset


def _print_summary(stats: dict) -> None:
    print("\nFINAL")
    print(f"Type:   {stats.get('file_type', 'jsonl.zst')}")
    print(f"Files:  {stats['num_files']:,}")
    print(f"Docs:   {stats['num_docs']:,}")
    print(f"Tokens: {stats['total_tokens']:,}")
    print(f"Tokens: {stats['total_tokens'] / 1e9:.3f}B")
    print(f"Avg/doc:{stats['avg_tokens_per_doc']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Count tokens in a dataset (JSONL.ZST or Parquet)."
    )
    parser.add_argument(
        "--root-dir",
        help="Root directory to scan recursively for data files.",
    )
    parser.add_argument(
        "--file-type",
        choices=["jsonl.zst", "parquet"],
        default="jsonl.zst",
        help="Type of data files to scan (default: jsonl.zst).",
    )
    parser.add_argument(
        "--text-key",
        default="text",
        help="Column / JSON key holding the text (default: text).",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--tokenizer-threads", type=int, default=2)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Parallel workers (default: min(cpu_count, num_files)).",
    )
    args = parser.parse_args()

    stats = estimate_tokens_in_dataset(
        root_dir=args.root_dir,
        text_key=args.text_key,
        file_type=args.file_type,
        batch_size=args.batch_size,
        tokenizer_threads=args.tokenizer_threads,
        max_workers=args.max_workers,
        show_progress=True,
    )
    _print_summary(stats)
