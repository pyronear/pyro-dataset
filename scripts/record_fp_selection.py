"""
CLI recording which train/val false positives the built datasets use.

The next build starts from these picks instead of clustering the whole pool
again (see src/pyro_dataset/fp/stable.py). Run it after every `dvc repro` that
adds or removes sequences, and commit the two files with the registries.

Manual, never a DVC stage: the files are an input of the builds, and a stage
would regenerate that state from its own output.

Annotator-sourced sequences are not recorded: the builds always pin them.

Usage:
    python scripts/record_fp_selection.py
    python scripts/record_fp_selection.py --dry-run

Arguments:
    --embeddings-dir   Per-split embeddings root, read for the pool
                       (default: data/interim/fp_sequence_embeddings).
    --sequential       Built sequential train/val dataset
                       (default: data/processed/sequential_train_val).
    --yolo             Built FP YOLO dataset (default: data/processed/fp_yolo).
    --output-dir       Where the two files live (default: data/raw).
    --dry-run          Print the outcome without writing.
"""

import argparse
import hashlib
import json
from pathlib import Path

SPLITS = ("train", "val")


def make_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record the train/val false positives the built datasets use."
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=Path("data/interim/fp_sequence_embeddings"),
    )
    parser.add_argument(
        "--sequential", type=Path, default=Path("data/processed/sequential_train_val")
    )
    parser.add_argument("--yolo", type=Path, default=Path("data/processed/fp_yolo"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def names(folder: Path) -> set[str]:
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found — build or `dvc pull` the dataset first")
    return {p.name for p in folder.iterdir()}


def merge(previous: list[str], built: set[str]) -> list[str]:
    """Previous order first, then the new picks in hash order.

    The builds drop from the end when a quota shrinks, so an alphabetical order
    would always drop the same cameras.
    """
    new = built - set(previous)
    return [f for f in previous if f in built] + sorted(
        new, key=lambda f: hashlib.sha256(f.encode()).hexdigest()
    )


def main() -> None:
    args = make_cli_parser().parse_args()
    pool = {
        split: json.loads(
            (args.embeddings_dir / split / "embeddings_meta.json").read_text()
        )["items"]
        for split in SPLITS
    }
    built = {"sequential": {}, "yolo": {}}
    for split in SPLITS:
        folders = names(args.sequential / split / "fp")
        images = names(args.yolo / "images" / split)
        built["sequential"][split] = {
            i["sequence_folder"] for i in pool[split] if i["sequence_folder"] in folders
        }
        built["yolo"][split] = {
            i["sequence_folder"] for i in pool[split] if i["image_name"] in images
        }

    for dataset, splits in built.items():
        path = args.output_dir / f"{dataset}_fp_selection.json"
        old = json.loads(path.read_text()) if path.is_file() else {}
        out = {s: merge(old.get(s, []), splits[s]) for s in SPLITS}
        for s in SPLITS:
            before, after = set(old.get(s, [])), set(out[s])
            print(
                f"{dataset:<10} {s:<5}: {len(after):>5} recorded  "
                f"+{len(after - before)} -{len(before - after)}"
            )
        if not args.dry_run:
            path.write_text(json.dumps(out, indent=2) + "\n")
    print("Dry run — nothing written." if args.dry_run else "Commit both files.")


if __name__ == "__main__":
    main()
