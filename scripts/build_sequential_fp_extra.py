"""
Build the train false positives left out of the sequential dataset.

`sequential_train_val/train` holds as many false positives as fires. This ships
the other eligible train false positives, so a training run can draw different
negatives at each epoch while keeping the 1:1 balance. Val and test are not
concerned.

A sequence showing the same artefact as a val or test false positive is left
out: a model could learn it by heart and look better than it is. So is one that
shares an image name with the train split: overlapping alerts, some of them
showing a fire that is labelled as such there.

Output structure:
    <output>/
      groups.json      {folder: artefact group}, for the sequences below AND
                       the false positives of sequential_train_val/train
      fp/
        <fp_sequence>/
          images/
          labels/

Usage:
    python scripts/build_sequential_fp_extra.py
"""

import argparse
import json
import shutil
from pathlib import Path

from pyro_dataset.constants import MIN_SEQUENCE_IMAGES
from pyro_dataset.fp.groups import artefact_groups


def split_extra(
    split_of: dict[str, str], groups: dict[str, str], selected: set[str]
) -> tuple[list[str], list[str]]:
    """`(extra, held_out)`: unselected train folders, and those among them set
    aside because their group also has a val or test sequence."""
    held_groups = {groups[f] for f, split in split_of.items() if split != "train"}
    rest = sorted(f for f, s in split_of.items() if s == "train" and f not in selected)
    return (
        [f for f in rest if groups[f] not in held_groups],
        [f for f in rest if groups[f] in held_groups],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default="data/raw/fp/registry.json")
    parser.add_argument("--data-dir", type=Path, default="data/raw/fp/data")
    parser.add_argument(
        "--recurring-objects",
        type=Path,
        default="data/raw/pyro-annotator/recurring_objects.json",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default="data/processed/sequential_train_val/train",
        help="The train split, whose false positives are already used.",
    )
    parser.add_argument(
        "--output", type=Path, default="data/processed/sequential_train_fp_extra"
    )
    args = parser.parse_args()

    sequences = [
        s
        for s in json.loads(args.registry.read_text())["sequences"]
        if len(list((args.data_dir / s["folder"] / "images").glob("*.jpg")))
        >= MIN_SEQUENCE_IMAGES
    ]
    groups = artefact_groups(
        sequences, args.data_dir, json.loads(args.recurring_objects.read_text())
    )
    selected = {p.name for p in (args.train_dir / "fp").iterdir() if p.is_dir()}
    extra, held_out = split_extra(
        {s["folder"]: s["split"] for s in sequences}, groups, selected
    )
    train_images = {p.name for p in args.train_dir.glob("*/*/images/*.jpg")}
    overlapping = [
        f
        for f in extra
        if any(p.name in train_images for p in (args.data_dir / f / "images").iterdir())
    ]
    extra = [f for f in extra if f not in overlapping]

    if args.output.exists():
        shutil.rmtree(args.output)
    (args.output / "fp").mkdir(parents=True)
    for folder in extra:
        for sub in ("images", "labels"):
            shutil.copytree(
                args.data_dir / folder / sub, args.output / "fp" / folder / sub
            )
    shipped = {f: groups[f] for f in sorted(selected | set(extra))}
    (args.output / "groups.json").write_text(json.dumps(shipped, indent=1) + "\n")

    new = set(shipped.values()) - {groups[f] for f in selected}
    print(
        f"{len(extra)} extra train false positives, {len(new)} artefacts not in train "
        f"yet; left out: {len(held_out)} (same artefact as val or test), "
        f"{len(overlapping)} (image shared with train)"
    )


if __name__ == "__main__":
    main()
