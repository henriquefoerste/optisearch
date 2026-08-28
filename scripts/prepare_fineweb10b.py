"""Downloads pre-tokenized FineWeb shards for `llama_pretrain_task`
(`optisearch/fitness/tasks.py`).

Fetches `.bin` files from the public `kjj0/fineweb10B-gpt2` dataset on
Hugging Face -- the same GPT-2-BPE-tokenized FineWeb shards used by
modded-nanogpt / the nanoGPT speedrun lineage. Each shard is a fixed
1024-byte header (magic number, format version, token count) followed by
raw `uint16` token ids; `optisearch/fitness/tasks.py::_read_token_shard`
memory-maps them directly with no tokenizer needed at train time.

Needs internet access. Run this once wherever that's available (a dev
machine, or the target server itself if it has any), then transfer the
output directory to wherever `llama_pretrain_task`'s `data_dir` should point
-- see `envs_cluster/fineweb10B/README.md` for packaging this the same way
as `envs_cluster/ollama_qwen/` for a server with none.

Usage:
    python scripts/prepare_fineweb10b.py --num-train-shards 4 --out-dir data/fineweb10B

Each shard is ~200MB (100M tokens); `--num-train-shards` should cover the
token budget your config needs -- see `llama_pretrain_task`'s docstring for
the chinchilla_multiplier -> token budget -> shard count math, or just look
at the "llama_pretrain_task: N params ... -> M train tokens" line it prints
on first run (it errors out immediately, before downloading anything itself,
if too few shards are present -- this script's job is just to fetch enough
of them up front).
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

_REPO = "kjj0/fineweb10B-gpt2"
_BASE_URL = f"https://huggingface.co/datasets/{_REPO}/resolve/main"
_MAX_TRAIN_SHARDS = 103  # fineweb_train_000001.bin .. fineweb_train_000103.bin, per the dataset's own layout


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  {dest.name}: already present, skipping")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  {dest.name}: downloading from {url}")
    try:
        urllib.request.urlretrieve(url, tmp)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"failed to download {url}: HTTP {exc.code}") from exc
    tmp.rename(dest)  # only the final name exists if the download actually completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--num-train-shards",
        type=int,
        default=4,
        help=f"number of fineweb_train_NNNNNN.bin shards to fetch (1-{_MAX_TRAIN_SHARDS}, ~200MB each); "
        "default 4 covers ~400M tokens, enough for the default 130M-class config at chinchilla_multiplier=0.15",
    )
    parser.add_argument("--out-dir", default="data/fineweb10B", help="destination directory")
    parser.add_argument("--skip-val", action="store_true", help="don't download the validation shard")
    args = parser.parse_args()

    if not 1 <= args.num_train_shards <= _MAX_TRAIN_SHARDS:
        print(f"error: --num-train-shards must be between 1 and {_MAX_TRAIN_SHARDS}", file=sys.stderr)
        raise SystemExit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_val:
        print("Validation shard:")
        _download(f"{_BASE_URL}/fineweb_val_000000.bin", out_dir / "fineweb_val_000000.bin")

    print(f"Training shards (1..{args.num_train_shards}):")
    for i in range(1, args.num_train_shards + 1):
        name = f"fineweb_train_{i:06d}.bin"
        _download(f"{_BASE_URL}/{name}", out_dir / name)

    print(f"Done. Shards are in {out_dir}/ -- point llama_pretrain_task's data_dir there.")


if __name__ == "__main__":
    main()
