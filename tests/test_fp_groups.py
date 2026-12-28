import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from build_sequential_fp_extra import split_extra

from pyro_dataset.fp.groups import artefact_groups


def _seq(root: Path, folder: str, camera: str, cx: float) -> dict:
    labels = root / folder / "labels"
    labels.mkdir(parents=True)
    (labels / "a.txt").write_text(f"99 {cx} 0.5 0.1 0.1 0.9\n")
    return {"folder": folder, "camera": camera}


def test_groups_follow_overlap_chains_cameras_and_recurring_objects(tmp_path: Path):
    seqs = [
        _seq(tmp_path, "a", "cam1", 0.50),
        _seq(tmp_path, "b", "cam1", 0.51),
        _seq(tmp_path, "c", "cam1", 0.52),  # overlaps b enough, not a
        _seq(tmp_path, "d", "cam2", 0.50),  # other camera
        _seq(tmp_path, "e", "cam1", 0.90),  # elsewhere
        _seq(tmp_path, "f", "cam3", 0.10),
    ]
    ledger = {"ro_1": {"ingested_folders": ["e", "f", "unknown"]}}
    groups = artefact_groups(seqs, tmp_path, ledger, match_iou=0.7)
    assert groups == {"a": "a", "b": "a", "c": "a", "d": "d", "e": "e", "f": "e"}


def test_extra_excludes_selected_and_artefacts_seen_in_val_or_test():
    split_of = {"a": "train", "b": "train", "c": "train", "d": "test", "e": "val"}
    groups = {"a": "a", "b": "a", "c": "c", "d": "c", "e": "e"}
    assert split_extra(split_of, groups, {"a"}) == (["b"], ["c"])
