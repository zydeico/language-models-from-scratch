#!/usr/bin/env python3
"""Download a Hugging Face dataset and write it as JSONL for this repo.

Author: Daniel Vázquez · jdanvz.com

Examples
--------
    # TinyStories, first 10,000 stories, streamed (no full download)
    python3 scripts/download_hf_data.py --dataset roneneldan/TinyStories \
        --split train --limit 10000 --streaming \
        --output data/hf/tinystories-10k.jsonl

    # WikiText-103 (config required), full train split
    python3 scripts/download_hf_data.py --dataset Salesforce/wikitext \
        --config wikitext-103-raw-v1 --split train \
        --output data/hf/wikitext103.jsonl

    # A preference dataset for DPO
    python3 scripts/download_hf_data.py \
        --dataset argilla/ultrafeedback-binarized-preferences-cleaned \
        --split train --limit 5000 --format dpo \
        --output data/hf/dpo.jsonl

Output format (one JSON object per line, see data/sample/README.md):
    --format text  -> {"text": "..."}                          (pretraining)
    --format sft   -> {"system": "...", "user": "...", "assistant": "..."}
    --format dpo   -> {"prompt": "...", "chosen": "...", "rejected": "..."}

Requires the optional data dependencies:
    pip install -r requirements-data.txt

Gated datasets need a Hugging Face token. Log in once with
`huggingface-cli login` or set the HF_TOKEN environment variable.
Never commit a token to git.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

INSTALL_HINT = """\
The Hugging Face `datasets` library is not installed.

Install the optional data dependencies:

    pip install -r requirements-data.txt

or directly:

    pip install "datasets>=2.19" "huggingface_hub>=0.23"

Then re-run this command. See docs/12-running-locally.md for the full
local setup and dataset guide.
"""

# Field names tried, in order, when --text-field is not given.
TEXT_FIELD_CANDIDATES = ("text", "content", "story", "document", "body", "passage")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download a Hugging Face dataset as repo-format JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", required=True,
                   help="Hugging Face dataset id, e.g. roneneldan/TinyStories")
    p.add_argument("--config", default=None,
                   help="Dataset config/subset, e.g. wikitext-103-raw-v1 or sample-10BT")
    p.add_argument("--split", default="train",
                   help="Split to read, e.g. train, validation, test")
    p.add_argument("--limit", type=int, default=None,
                   help="Maximum rows to write (default: all). Use this to subsample.")
    p.add_argument("--text-field", default=None,
                   help="Column containing the text (default: auto-detect "
                        + "/".join(TEXT_FIELD_CANDIDATES) + ")")
    p.add_argument("--format", choices=("text", "sft", "dpo"), default="text",
                   help="Output JSONL format used by this repo")
    p.add_argument("--streaming", action="store_true",
                   help="Stream rows instead of downloading the whole dataset first. "
                        "Strongly recommended with --limit on large datasets.")
    p.add_argument("--output", required=True,
                   help="Output .jsonl path, e.g. data/hf/tinystories-10k.jsonl")
    p.add_argument("--min-chars", type=int, default=1,
                   help="Skip text rows shorter than this many characters")
    return p.parse_args()


def to_record(row: dict, fmt: str, text_field: str | None) -> dict | None:
    """Map one dataset row to this repo's JSONL record, or None to skip it."""
    if fmt == "dpo":
        prompt = row.get("prompt") or row.get("instruction") or ""
        chosen = row.get("chosen") or ""
        rejected = row.get("rejected") or ""
        # Some preference sets store chosen/rejected as chat message lists.
        if isinstance(chosen, list):
            chosen = chosen[-1].get("content", "") if chosen else ""
        if isinstance(rejected, list):
            rejected = rejected[-1].get("content", "") if rejected else ""
        if not (str(chosen).strip() and str(rejected).strip()):
            return None
        return {"prompt": str(prompt), "chosen": str(chosen), "rejected": str(rejected)}

    if fmt == "sft":
        system = row.get("system") or "You are a helpful assistant."
        user = row.get("user") or row.get("instruction") or row.get("prompt") or ""
        assistant = row.get("assistant") or row.get("response") or row.get("output") or ""
        if not (str(user).strip() and str(assistant).strip()):
            return None
        return {"system": str(system), "user": str(user), "assistant": str(assistant)}

    field = text_field
    if field is None:
        field = next((c for c in TEXT_FIELD_CANDIDATES if c in row), None)
    if field is None or field not in row:
        raise KeyError(
            f"No text column found. Row has columns {sorted(row)}. "
            "Pass --text-field <column> explicitly."
        )
    text = row[field]
    if not isinstance(text, str):
        text = str(text)
    return {"text": text}


def main() -> int:
    args = parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 2

    print(f"dataset={args.dataset} config={args.config} split={args.split} "
          f"streaming={args.streaming} limit={args.limit} format={args.format}")
    try:
        ds = load_dataset(
            args.dataset,
            args.config,
            split=args.split,
            streaming=args.streaming,
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:  # gated, wrong config/split, offline, ...
        print(f"\nCould not load {args.dataset!r}: {exc}\n", file=sys.stderr)
        print("Checklist:", file=sys.stderr)
        print("  1. Dataset id and --config/--split exist on huggingface.co/datasets",
              file=sys.stderr)
        print("  2. Gated dataset? Accept its terms on the dataset page, then run",
              file=sys.stderr)
        print("     `huggingface-cli login` or set HF_TOKEN (never commit the token).",
              file=sys.stderr)
        print("  3. Large dataset? Add --streaming --limit N to avoid a full download.",
              file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    written = skipped = 0
    try:
        with open(args.output, "w", encoding="utf-8") as fh:
            for row in ds:
                if args.limit is not None and written >= args.limit:
                    break
                try:
                    record = to_record(row, args.format, args.text_field)
                except KeyError as exc:
                    print(f"\n{exc}", file=sys.stderr)
                    return 1
                if record is None or (
                    args.format == "text" and len(record["text"].strip()) < args.min_chars
                ):
                    skipped += 1
                    continue
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                if written % 1000 == 0:
                    print(f"  ... {written:,} rows written")
    except KeyboardInterrupt:
        print("\nInterrupted; partial file kept.", file=sys.stderr)

    size_mb = os.path.getsize(args.output) / 1e6 if os.path.exists(args.output) else 0.0
    print(f"done: rows={written:,} skipped={skipped:,} output={args.output} "
          f"size={size_mb:.1f} MB")
    if written:
        print("Next steps:")
        print(f"  python3 scripts/train_tokenizer.py --input {args.output} --vocab-size 8192")
        print(f"  python3 scripts/prepare_data.py --input {args.output} --seq-len 512")
        print(f"  python3 scripts/train_slm.py --preset tiny --data {args.output} --steps 500")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
