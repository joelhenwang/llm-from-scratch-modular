#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import List, Dict, Any


def list_parquet_files(input_root: Path) -> List[Path]:
    files = sorted(input_root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {input_root}")
    return files


def get_file_info(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "path": path,
        "size_bytes": stat.st_size,
    }


def distribute_by_count(files: List[Dict[str, Any]], train_ratio: float):
    split_idx = max(1, int(len(files) * train_ratio))
    train = files[:split_idx]
    val = files[split_idx:]
    if not val:
        raise ValueError(
            "Validation split is empty. Need more files or lower train_ratio."
        )
    return train, val


def distribute_by_bytes(files: List[Dict[str, Any]], train_ratio: float):
    total = sum(f["size_bytes"] for f in files)
    target_train = total * train_ratio

    train = []
    val = []
    running = 0

    for f in files:
        if running < target_train:
            train.append(f)
            running += f["size_bytes"]
        else:
            val.append(f)

    if not val:
        # force at least one file into val
        val = [train.pop()]
    return train, val


def copy_or_link(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        return

    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def write_split(
    split_name: str,
    files: List[Dict[str, Any]],
    src_root: Path,
    dst_root: Path,
    mode: str,
) -> Dict[str, Any]:
    written = []
    total_bytes = 0

    for f in files:
        src = f["path"]
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        copy_or_link(src, dst, mode)
        total_bytes += f["size_bytes"]
        written.append(
            {
                "source": str(src),
                "relative_path": str(rel),
                "size_bytes": f["size_bytes"],
                "output": str(dst),
            }
        )

    return {
        "split": split_name,
        "num_files": len(files),
        "total_bytes": total_bytes,
        "files": written,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input-root", type=str, required=True, help="Compacted parquet dataset root"
    )
    ap.add_argument(
        "--output-parent",
        type=str,
        default=".",
        help="Where to create <seed>_parquet_train and <seed>_parquet_val",
    )
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--split-by",
        type=str,
        default="bytes",
        choices=["count", "bytes"],
        help="How to approximate the 80/20 split",
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="hardlink",
        choices=["copy", "hardlink", "symlink"],
        help="How to materialize the split files",
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    input_root = Path(args.input_root).resolve()
    output_parent = Path(args.output_parent).resolve()

    train_root = output_parent / f"{args.seed}_parquet_train"
    val_root = output_parent / f"{args.seed}_parquet_val"
    manifest_path = output_parent / f"{args.seed}_split_manifest.json"

    if (
        train_root.exists() or val_root.exists() or manifest_path.exists()
    ) and not args.overwrite:
        raise FileExistsError(
            f"Split outputs already exist for seed={args.seed}. "
            f"Use --overwrite or choose another seed."
        )

    if args.overwrite:
        if train_root.exists():
            shutil.rmtree(train_root)
        if val_root.exists():
            shutil.rmtree(val_root)
        if manifest_path.exists():
            manifest_path.unlink()

    files = [get_file_info(p) for p in list_parquet_files(input_root)]

    rng = random.Random(args.seed)
    rng.shuffle(files)

    if args.split_by == "count":
        train_files, val_files = distribute_by_count(files, args.train_ratio)
    else:
        train_files, val_files = distribute_by_bytes(files, args.train_ratio)

    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    train_info = write_split(
        split_name="train",
        files=train_files,
        src_root=input_root,
        dst_root=train_root,
        mode=args.mode,
    )
    val_info = write_split(
        split_name="val",
        files=val_files,
        src_root=input_root,
        dst_root=val_root,
        mode=args.mode,
    )

    manifest = {
        "seed": args.seed,
        "input_root": str(input_root),
        "train_ratio": args.train_ratio,
        "split_by": args.split_by,
        "mode": args.mode,
        "train": train_info,
        "val": val_info,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Created train split -> {train_root}")
    print(f"Created val split   -> {val_root}")
    print(f"Wrote manifest      -> {manifest_path}")
    print()
    print(
        f"Train: {train_info['num_files']} files, "
        f"{train_info['total_bytes'] / (1024 * 1024):.2f} MB"
    )
    print(
        f"Val:   {val_info['num_files']} files, "
        f"{val_info['total_bytes'] / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
