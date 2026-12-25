"""Keep the train/val false positives stable from one release to the next.

`two_stage_select` runs KMeans over the whole pool, so removing a handful of
sequences re-rolls about a quarter of its picks: v4.9.0 reviewed 44 false
positives and swapped more than 500 others. Two releases then differ by far
more than the change being released, and models trained on them cannot be
compared.

The builds therefore start from the previous release's picks, recorded in a
git-committed file, and cluster only to fill the slots left open. Unlike the
test lockfile this is not append-only: a recorded folder that left the pool is
skipped, and when the quota shrinks the last recorded picks go first.

`scripts/record_fp_selection.py` writes the files from the built datasets.
"""

import json
from pathlib import Path

import numpy as np

from pyro_dataset.fp.selection import (
    iou_xyxyn,
    load_seq_boxes,
    nms_top1,
    two_stage_select,
)


def load_recorded(path: Path, split: str) -> list[str]:
    """Folders recorded for a split. A missing file is an error: falling back
    to an empty list would silently re-roll the whole selection."""
    if not path.is_file():
        raise SystemExit(f"missing recorded FP selection {path} — restore it from git")
    return json.loads(path.read_text())[split]


def stable_select(
    items: list[dict],
    embeddings: np.ndarray,
    data_dir: Path,
    quota: int,
    recorded: list[str],
    nms_iou: float = 0.3,
    match_iou: float = 0.7,
    seed: int = 0,
) -> list[int]:
    """Indices of the recorded picks still in the pool, topped up to `quota`.

    A candidate showing the same artefact as a kept pick (same camera, main
    boxes overlapping) is not used to fill, as in `two_stage_select`.
    """
    index = {item["sequence_folder"]: i for i, item in enumerate(items)}
    kept = [index[f] for f in recorded if f in index][: max(quota, 0)]
    missing = quota - len(kept)
    if missing <= 0:
        return kept

    boxes = {
        i: nms_top1(load_seq_boxes(data_dir / item["sequence_folder"]), nms_iou)
        for i, item in enumerate(items)
    }
    # Follow overlap chains (A-B, B-C): the whole group is one artefact.
    free = set(boxes) - set(kept)
    frontier = list(kept)
    while frontier:
        a = frontier.pop()
        if boxes[a] is None:
            continue
        same = {
            b
            for b in free
            if items[b]["camera"] == items[a]["camera"]
            and boxes[b] is not None
            and iou_xyxyn(boxes[a], boxes[b]) > match_iou
        }
        free -= same
        frontier.extend(same)
    free = sorted(free)

    filled = two_stage_select(
        items=[items[i] for i in free],
        embeddings=embeddings[free],
        data_dir=data_dir,
        quota=missing,
        nms_iou=nms_iou,
        match_iou=match_iou,
        seed=seed,
    )
    return kept + [free[j] for j in filled]
