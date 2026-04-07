import os
import io
import json
import random
from pathlib import Path
from typing import Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

import zstandard as zstd
import tiktoken


class JsonlZstTokenDataset(IterableDataset):
    """
    This class creates a PyTorch dataset that STREAMS text from many
    compressed .jsonl.zst files.

    What this dataset does:
    1. Finds all .jsonl.zst files inside a root folder and its subfolders
    2. Opens them one by one
    3. Reads each line as JSON
    4. Extracts the text field
    5. Tokenizes the text using the GPT-2 tokenizer from tiktoken
    6. Packs the tokens into fixed-length chunks for language model training

    Why "IterableDataset" instead of normal Dataset?
    ------------------------------------------------
    A normal Dataset is usually for data where you can easily say:
        "give me sample number 12345"
    But here, the data is compressed, spread across many files, and we want
    to stream it progressively without loading everything into RAM.

    So instead of random access, we ITERATE through the data from start to end.
    """

    def __init__(
        self,
        root_dir: str,
        text_key: str = "text",
        seq_len: int = 1024,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        shuffle_files: bool = True,
        seed: int = 42,
        recursive_pattern: str = "*.jsonl.zst",
    ):
        """
        root_dir:
            Root folder where your dataset lives, for example "datasets"

        text_key:
            Name of the JSON field that contains the text.
            Example JSONL line:
                {"text": "Hello world"}
            Here the key is "text".

        seq_len:
            Length of each training sequence in number of TOKENS, not characters.

        bos_token_id:
            Optional "Beginning Of Sequence" token.
            Some models like having a special token before each text.

        eos_token_id:
            Optional "End Of Sequence" token.
            Some models like having a special token after each text.

        shuffle_files:
            If True, shuffle the file order before reading them.

        seed:
            Random seed used for deterministic file shuffling.

        recursive_pattern:
            File pattern to search for under root_dir and subfolders.
        """
        super().__init__()

        # Convert the root folder string into a Path object so working with files is easier.
        self.root_dir = Path(root_dir)

        # Store user configuration inside the object.
        self.text_key = text_key
        self.seq_len = seq_len
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.shuffle_files = shuffle_files
        self.seed = seed
        self.recursive_pattern = recursive_pattern

        # Load the GPT-2 tokenizer from tiktoken.
        #
        # What is a tokenizer?
        # --------------------
        # A language model does NOT read raw text directly.
        # It reads integers called "token IDs".
        #
        # Example:
        #   "Hello world"
        # may become something like:
        #   [15496, 995]
        #
        # These numbers are what the model actually trains on.
        self.enc = tiktoken.get_encoding("gpt2")

        # Find all matching files recursively inside root_dir.
        #
        # Example:
        # datasets/
        #   a/file1.jsonl.zst
        #   a/file2.jsonl.zst
        #   b/file3.jsonl.zst
        #
        # self.files becomes a list of Path objects pointing to those files.
        self.files = sorted(self.root_dir.rglob(self.recursive_pattern))

        # Safety check: if no files were found, stop immediately with a clear error.
        if not self.files:
            raise FileNotFoundError(
                f"No files matching '{self.recursive_pattern}' found under {self.root_dir}"
            )

    def _shard_files_for_worker(self) -> List[Path]:
        """
        Split files across DataLoader workers to avoid duplicated reading.

        Why is this needed?
        -------------------
        When num_workers > 0 in PyTorch DataLoader, multiple worker processes
        are created to load data in parallel.

        If we do NOT split the files between workers, then every worker would
        read the SAME files, which means duplicated training data.

        Example:
            files = [f0, f1, f2, f3]
            num_workers = 2

        Worker 0 gets:
            [f0, f2]

        Worker 1 gets:
            [f1, f3]
        """
        # Ask PyTorch whether this dataset is being loaded inside a worker process.
        worker_info = get_worker_info()

        # Make a copy of the file list.
        files = list(self.files)

        # Optionally shuffle file order.
        #
        # Important:
        # This shuffles FILES, not individual lines inside each file.
        # It is still useful because it changes the order in which chunks are read.
        if self.shuffle_files:
            rng = random.Random(self.seed)
            rng.shuffle(files)

        # If there are no worker processes (single-process loading),
        # just return all files.
        if worker_info is None:
            return files

        # If there ARE multiple workers, split the file list so each worker
        # gets a different slice.
        #
        # Python slicing explanation:
        # files[start :: step]
        #
        # For worker 0 among 4 workers:
        #     files[0::4] -> file 0, 4, 8, ...
        #
        # For worker 1 among 4 workers:
        #     files[1::4] -> file 1, 5, 9, ...
        return files[worker_info.id :: worker_info.num_workers]

    def _read_jsonl_zst(self, path: Path) -> Iterator[dict]:
        """
        Open one .jsonl.zst file and yield one JSON object per line.

        What is .jsonl.zst?
        -------------------
        - jsonl = JSON Lines
          Each line is an independent JSON object.
        - zst = zstd compressed

        Example file contents after decompression:
            {"text": "Hello"}
            {"text": "How are you?"}
            {"text": "Goodbye"}

        This function streams the file line-by-line instead of loading
        the whole file into memory.
        """
        # Open the compressed file in binary mode ("rb" = read bytes).
        with open(path, "rb") as fh:
            # Create a Zstandard decompressor object.
            dctx = zstd.ZstdDecompressor()

            # stream_reader lets us read the compressed file progressively.
            with dctx.stream_reader(fh) as reader:
                # Convert decompressed bytes into UTF-8 text lines.
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")

                # Read the file line by line.
                for line_num, line in enumerate(text_stream, start=1):
                    # Remove spaces/newlines around the line.
                    line = line.strip()

                    # Skip empty lines.
                    if not line:
                        continue

                    try:
                        # Convert the line from JSON text into a Python dictionary.
                        #
                        # Example:
                        #   '{"text": "hello"}'
                        # becomes:
                        #   {"text": "hello"}
                        yield json.loads(line)

                    except json.JSONDecodeError:
                        # If one line is malformed JSON, skip it instead of crashing.
                        continue

    def _iter_token_ids(self) -> Iterator[int]:
        """
        Yield token IDs continuously from all files.

        High-level idea:
        ----------------
        We go through:
            file -> line -> text -> tokens

        and yield token IDs one by one.

        Example:
            text = "Hello world"
            token_ids = [15496, 995]

        Then this function yields:
            15496
            995

        and continues for the next text, and the next, etc.
        """
        # Get the subset of files assigned to this worker.
        files = self._shard_files_for_worker()

        # Read one file at a time.
        for path in files:
            # Read one JSON object (one line) at a time from the file.
            for obj in self._read_jsonl_zst(path):
                # Get the text field from the JSON object.
                text = obj.get(self.text_key)

                # Skip entries that do not contain valid text.
                if not text or not isinstance(text, str):
                    continue

                # Tokenize the raw text into a list of integer token IDs.
                #
                # Example:
                #   "The cat sat."
                # becomes something like:
                #   [464, 3797, 3332, 13]
                #
                # Important:
                # These exact numbers are tokenizer-specific.
                token_ids = self.enc.encode_ordinary(text)

                # Optionally add a BOS token before the text.
                if self.bos_token_id is not None:
                    yield self.bos_token_id

                # Yield token IDs one by one.
                for tid in token_ids:
                    yield tid

                # Optionally add an EOS token after the text.
                if self.eos_token_id is not None:
                    yield self.eos_token_id

    def __iter__(self) -> Iterator[dict]:
        """
        Main PyTorch iteration method.

        This is where raw token IDs are packed into fixed-length training samples.

        Why do we need fixed-length chunks?
        -----------------------------------
        Neural networks train more efficiently when inputs in a batch all have
        the same shape.

        If seq_len = 1024, then each sample should contain exactly 1024 input tokens.

        For causal language modeling, we also create labels by shifting by 1.

        Example:
            chunk = [10, 20, 30, 40, 50]

        Then:
            input_ids = [10, 20, 30, 40]
            labels    = [20, 30, 40, 50]

        The model sees [10, 20, 30, 40]
        and tries to predict the "next token" at each position:
            predict 20 after 10
            predict 30 after 20
            predict 40 after 30
            predict 50 after 40

        That is the core training objective of a next-token language model.
        """
        # Temporary storage for incoming token IDs before we have enough
        # to make one full training chunk.
        buffer: List[int] = []

        # Read token IDs continuously from all dataset files.
        for tid in self._iter_token_ids():
            # Add each token to the buffer.
            buffer.append(tid)

            # We need seq_len + 1 tokens to create:
            # - seq_len input tokens
            # - seq_len target tokens shifted by one position
            while len(buffer) >= self.seq_len + 1:
                # Take the first seq_len + 1 tokens.
                chunk = buffer[: self.seq_len + 1]

                # Move the buffer forward by seq_len tokens.
                #
                # Why not seq_len + 1?
                # Because using self.seq_len creates overlapping continuity:
                #
                # chunk 1 uses tokens [0 ... 1024]
                # next chunk starts from token [1024 ...]
                #
                # This keeps the stream continuous.
                buffer = buffer[self.seq_len :]

                # Inputs are all tokens except the last one.
                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)

                # Labels are all tokens except the first one.
                labels = torch.tensor(chunk[1:], dtype=torch.long)

                # Yield one training example as a dictionary.
                #
                # Shapes:
                #   input_ids: [seq_len]
                #   labels:    [seq_len]
                yield {
                    "input_ids": input_ids,
                    "labels": labels,
                }


def collate_fn(batch):
    """
    Combine multiple individual samples into one batch.

    What comes into this function?
    ------------------------------
    The dataset yields samples like:
        {
            "input_ids": tensor of shape [seq_len],
            "labels": tensor of shape [seq_len]
        }

    If batch_size = 8, then `batch` is a list of 8 such samples.

    The goal of collate_fn is to stack them into bigger tensors:
        input_ids: [batch_size, seq_len]
        labels:    [batch_size, seq_len]

    Example:
        8 samples of shape [1024]
    become:
        1 tensor of shape [8, 1024]
    """

    # Stack all input_ids tensors along a new batch dimension.
    input_ids = torch.stack([item["input_ids"] for item in batch], dim=0)

    # Stack all labels tensors along a new batch dimension.
    labels = torch.stack([item["labels"] for item in batch], dim=0)

    # Return the batch in the format expected by most training loops.
    return {"input_ids": input_ids, "labels": labels}


def create_dataloader(
    root_dir: str,
    text_key: str = "text",
    seq_len: int = 1024,
    batch_size: int = 8,
    num_workers: int = 2,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
):
    """
    Helper function to create the dataset and wrap it in a DataLoader.

    Difference between Dataset and DataLoader:
    -----------------------------------------
    - Dataset:
        defines HOW to read one sample at a time
    - DataLoader:
        defines HOW to batch samples, use workers, and feed training efficiently

    Parameters:
    -----------
    root_dir:
        Path to your dataset folder

    text_key:
        JSON field containing the text

    seq_len:
        Number of tokens per training sample

    batch_size:
        Number of samples per batch

    num_workers:
        Number of worker processes used for loading data in parallel

    bos_token_id / eos_token_id:
        Optional special tokens before/after each text
    """

    # Create the streaming dataset object.
    dataset = JsonlZstTokenDataset(
        root_dir=root_dir,
        text_key=text_key,
        seq_len=seq_len,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )

    # Wrap the dataset in a DataLoader.
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        # pin_memory=True can make transfer to GPU faster in many cases
        # when later doing .cuda(non_blocking=True)
        pin_memory=True,
    )

    return loader
