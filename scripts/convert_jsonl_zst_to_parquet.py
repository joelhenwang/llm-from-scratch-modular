#!/usr/bin/env python3
import argparse
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd


SCHEMA = pa.schema(
    [
        ("text", pa.string()),
        ("source_file", pa.string()),
        ("relative_path", pa.string()),
        ("subset", pa.string()),
        ("line_number", pa.int64()),
        ("n_chars", pa.int64()),
    ]
)


def iter_jsonl_zst(path: Path):
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line_num, line in enumerate(text_stream, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line), line_num
                except json.JSONDecodeError:
                    continue


def extract_text(obj: dict, candidate_keys: list[str]) -> Optional[str]:
    for key in candidate_keys:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def convert_one_file(
    src_path_str: str,
    input_root_str: str,
    output_root_str: str,
    text_keys: list[str],
    batch_size: int,
    compression: str,
    overwrite: bool,
    arrow_cpu_count: Optional[int],
) -> dict:
    src_path = Path(src_path_str)
    input_root = Path(input_root_str)
    output_root = Path(output_root_str)

    if arrow_cpu_count is not None:
        pa.set_cpu_count(max(1, arrow_cpu_count))

    rel = src_path.relative_to(input_root)
    subset = rel.parts[0] if len(rel.parts) > 1 else "root"

    out_path = output_root / rel.with_suffix("").with_suffix(".parquet")
    meta_path = out_path.with_suffix(".meta.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not overwrite:
        return {
            "status": "skipped",
            "input": str(src_path),
            "output": str(out_path),
            "rows": None,
        }

    tmp_path = out_path.with_suffix(".parquet.tmp")

    rows = {
        "text": [],
        "source_file": [],
        "relative_path": [],
        "subset": [],
        "line_number": [],
        "n_chars": [],
    }

    written = 0
    kept = 0
    seen = 0
    writer = None

    try:
        for obj, line_num in iter_jsonl_zst(src_path):
            seen += 1
            text = extract_text(obj, text_keys)
            if not text:
                continue

            kept += 1
            rows["text"].append(text)
            rows["source_file"].append(src_path.name)
            rows["relative_path"].append(str(rel))
            rows["subset"].append(subset)
            rows["line_number"].append(line_num)
            rows["n_chars"].append(len(text))

            if len(rows["text"]) >= batch_size:
                table = pa.Table.from_pydict(rows, schema=SCHEMA)

                if writer is None:
                    writer = pq.ParquetWriter(
                        tmp_path,
                        schema=SCHEMA,
                        compression=compression,
                    )

                writer.write_table(table)
                written += len(rows["text"])
                rows = {k: [] for k in rows}

        if rows["text"]:
            table = pa.Table.from_pydict(rows, schema=SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(
                    tmp_path,
                    schema=SCHEMA,
                    compression=compression,
                )
            writer.write_table(table)
            written += len(rows["text"])

        if writer is not None:
            writer.close()
            writer = None
        else:
            # no valid rows; write empty parquet so resumability still works
            empty_table = pa.Table.from_pydict(
                {name: [] for name in SCHEMA.names},
                schema=SCHEMA,
            )
            pq.write_table(empty_table, tmp_path, compression=compression)

        os.replace(tmp_path, out_path)

        meta = {
            "input": str(src_path),
            "output": str(out_path),
            "seen_lines": seen,
            "kept_rows": kept,
            "written_rows": written,
            "text_keys": text_keys,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            "status": "ok",
            "input": str(src_path),
            "output": str(out_path),
            "rows": written,
        }

    except Exception as e:
        if writer is not None:
            writer.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return {
            "status": "error",
            "input": str(src_path),
            "output": str(out_path),
            "error": repr(e),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=str, required=True)
    ap.add_argument("--output-root", type=str, required=True)
    ap.add_argument("--text-keys", nargs="+", default=["text", "content", "raw_text"])
    ap.add_argument("--batch-size", type=int, default=10000)
    ap.add_argument("--compression", type=str, default="zstd")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    ap.add_argument("--arrow-cpu-count", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    files = sorted(input_root.rglob("*.jsonl.zst"))
    if not files:
        raise FileNotFoundError(f"No .jsonl.zst files found under {input_root}")

    print(f"Found {len(files)} input files")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(
                convert_one_file,
                str(path),
                str(input_root),
                str(output_root),
                args.text_keys,
                args.batch_size,
                args.compression,
                args.overwrite,
                args.arrow_cpu_count,
            )
            for path in files
        ]

        for i, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results.append(res)
            if res["status"] == "ok":
                print(
                    f"[{i}/{len(files)}] OK      {res['input']} -> {res['output']} ({res['rows']:,} rows)"
                )
            elif res["status"] == "skipped":
                print(f"[{i}/{len(files)}] SKIP    {res['input']}")
            else:
                print(f"[{i}/{len(files)}] ERROR   {res['input']} :: {res['error']}")

    ok = sum(r["status"] == "ok" for r in results)
    skipped = sum(r["status"] == "skipped" for r in results)
    errors = sum(r["status"] == "error" for r in results)

    print()
    print(f"Done. ok={ok}, skipped={skipped}, errors={errors}")


if __name__ == "__main__":
    main()
