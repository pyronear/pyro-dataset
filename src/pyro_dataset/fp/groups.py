"""Group false-positive sequences that show the same artefact.

Same rule as stage 1 of `two_stage_select` (same camera, main boxes
overlapping, chains followed), plus the annotator's recurring objects. Kept out
of `selection.py`, which is a dep of `compute_fp_embeddings`.
"""

from collections import defaultdict
from pathlib import Path

from pyro_dataset.fp.selection import UnionFind, iou_xyxyn, load_seq_boxes, nms_top1


def artefact_groups(
    sequences: list[dict],
    data_dir: Path,
    ledger: dict,
    nms_iou: float = 0.3,
    match_iou: float = 0.7,
) -> dict[str, str]:
    """Map each folder to its group, named after the group's first folder."""
    folders = [s["folder"] for s in sequences]
    boxes = [nms_top1(load_seq_boxes(data_dir / f), nms_iou) for f in folders]
    uf = UnionFind(len(folders))

    by_camera: dict[str, list[int]] = defaultdict(list)
    for i, seq in enumerate(sequences):
        if boxes[i] is not None:
            by_camera[seq["camera"]].append(i)
    for members in by_camera.values():
        for n, a in enumerate(members):
            for b in members[n + 1 :]:
                if iou_xyxyn(boxes[a], boxes[b]) > match_iou:
                    uf.union(a, b)

    index = {f: i for i, f in enumerate(folders)}
    for entry in ledger.values():
        same = [index[f] for f in entry.get("ingested_folders", []) if f in index]
        for i in same[1:]:
            uf.union(same[0], i)

    names: dict[int, str] = {}
    for f in sorted(folders):
        names.setdefault(uf.find(index[f]), f)
    return {f: names[uf.find(index[f])] for f in folders}
