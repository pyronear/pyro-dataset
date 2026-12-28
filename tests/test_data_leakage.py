"""
Tests to detect data leakage between train/val/test splits in processed datasets.

Two types of leakage are checked:

1. Image-level: the same image filename appears in multiple splits.
2. Sequence-level (sequential datasets only): the same sequence folder appears
   in multiple splits. Each folder corresponds to one labelled event — images
   from the same sequence must not span splits.

Note: same-camera images across splits are acceptable (a camera can contribute
to both train and test on different events). Only exact duplicates (images) or
the same sequence event (sequential datasets) are flagged.

Raw pools are also checked by content: a folder name may sit in one registry
only, and an image (md5) in one folder only — overlapping platform alerts share
frames under different names, which name-based checks cannot see.

Datasets covered:
- wildfire_yolo      – merged YOLO dataset (images/train, images/val, images/test)
- yolo_train_val     – YOLO train/val (images/train, images/val)  \\ checked against
- yolo_test          – YOLO test      (images/test)               //
- sequential_train_val + sequential_test – sequential datasets for wildfire and fp
- sequential_train_fp_extra – train false positives beyond the 1:1 balance
"""

import collections
import hashlib
import json
from pathlib import Path

import pytest

from pyro_dataset.constants import MIN_SEQUENCE_IMAGES

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _yolo_images(split_dir: Path) -> set[str]:
    """Return the set of image stems in a flat YOLO split directory."""
    return {p.stem for p in split_dir.glob("*.jpg")}


def _seq_folders(category_dir: Path) -> set[str]:
    """Return the set of sequence folder names in a sequential category dir."""
    return {p.name for p in category_dir.iterdir() if p.is_dir()}


def _seq_images(category_dir: Path) -> set[str]:
    """Return the set of image stems across all sequences in a sequential dir."""
    return {p.stem for p in category_dir.glob("*/images/*.jpg")}


def _skip_if_missing(*dirs: Path) -> None:
    missing = [str(d) for d in dirs if not d.exists()]
    if missing:
        pytest.skip(f"Data not available (run `dvc pull`): {missing}")


# ---------------------------------------------------------------------------
# wildfire_yolo – image leakage between splits
# ---------------------------------------------------------------------------

WILDFIRE_YOLO_IMAGES = PROCESSED / "wildfire_yolo" / "images"

YOLO_SPLIT_PAIRS = [
    ("train", "test"),
    ("val", "test"),
    ("train", "val"),
]


@pytest.mark.parametrize("split_a,split_b", YOLO_SPLIT_PAIRS)
def test_wildfire_yolo_no_image_leakage(split_a: str, split_b: str) -> None:
    """No image filename should appear in two splits of wildfire_yolo."""
    dir_a = WILDFIRE_YOLO_IMAGES / split_a
    dir_b = WILDFIRE_YOLO_IMAGES / split_b
    _skip_if_missing(dir_a, dir_b)

    overlap = _yolo_images(dir_a) & _yolo_images(dir_b)
    assert not overlap, (
        f"wildfire_yolo image leakage ({split_a} ∩ {split_b}): "
        f"{len(overlap)} duplicate(s), e.g. {sorted(overlap)[:3]}"
    )


# ---------------------------------------------------------------------------
# yolo_train_val vs yolo_test – image leakage
# ---------------------------------------------------------------------------

YOLO_TRAIN_VAL_IMAGES = PROCESSED / "yolo_train_val" / "images"
YOLO_TEST_IMAGES = PROCESSED / "yolo_test" / "images" / "test"

YOLO_CROSS_PAIRS = [
    (YOLO_TRAIN_VAL_IMAGES / "train", "train"),
    (YOLO_TRAIN_VAL_IMAGES / "val", "val"),
]


@pytest.mark.parametrize("train_val_dir,tv_name", YOLO_CROSS_PAIRS)
def test_yolo_datasets_no_image_leakage(train_val_dir: Path, tv_name: str) -> None:
    """No image in yolo_test should duplicate an image in yolo_train_val."""
    _skip_if_missing(train_val_dir, YOLO_TEST_IMAGES)

    overlap = _yolo_images(train_val_dir) & _yolo_images(YOLO_TEST_IMAGES)
    assert not overlap, (
        f"yolo image leakage ({tv_name} ∩ test): "
        f"{len(overlap)} duplicate(s), e.g. {sorted(overlap)[:3]}"
    )


# ---------------------------------------------------------------------------
# Sequential datasets – sequence-folder and image leakage
# ---------------------------------------------------------------------------

SEQ_TRAIN_VAL = PROCESSED / "sequential_train_val"
SEQ_TEST = PROCESSED / "sequential_test"

SEQ_CATEGORIES = ["wildfire", "fp"]

SEQ_SPLIT_PAIRS = [
    (SEQ_TRAIN_VAL / "train", SEQ_TRAIN_VAL / "val", "train", "val"),
    (SEQ_TRAIN_VAL / "train", SEQ_TEST / "test", "train", "test"),
    (SEQ_TRAIN_VAL / "val", SEQ_TEST / "test", "val", "test"),
]


@pytest.mark.parametrize("category", SEQ_CATEGORIES)
@pytest.mark.parametrize("dir_a,dir_b,name_a,name_b", SEQ_SPLIT_PAIRS)
def test_sequential_no_sequence_leakage(
    dir_a: Path, dir_b: Path, name_a: str, name_b: str, category: str
) -> None:
    """No sequence folder should appear in two sequential splits."""
    cat_a = dir_a / category
    cat_b = dir_b / category
    _skip_if_missing(cat_a, cat_b)

    overlap = _seq_folders(cat_a) & _seq_folders(cat_b)
    assert not overlap, (
        f"Sequential [{category}] sequence leakage ({name_a} ∩ {name_b}): "
        f"{len(overlap)} sequence(s) shared, e.g. {sorted(overlap)[:3]}"
    )


@pytest.mark.parametrize("category", SEQ_CATEGORIES)
@pytest.mark.parametrize("dir_a,dir_b,name_a,name_b", SEQ_SPLIT_PAIRS)
def test_sequential_no_image_leakage(
    dir_a: Path, dir_b: Path, name_a: str, name_b: str, category: str
) -> None:
    """No image filename should appear in two sequential splits."""
    cat_a = dir_a / category
    cat_b = dir_b / category
    _skip_if_missing(cat_a, cat_b)

    overlap = _seq_images(cat_a) & _seq_images(cat_b)
    assert not overlap, (
        f"Sequential [{category}] image leakage ({name_a} ∩ {name_b}): "
        f"{len(overlap)} image(s) shared, e.g. {sorted(overlap)[:3]}"
    )


@pytest.mark.parametrize("split_dir", [SEQ_TRAIN_VAL, SEQ_TEST])
def test_sequential_sequences_have_enough_images(split_dir: Path) -> None:
    """The temporal model gets at least MIN_SEQUENCE_IMAGES frames per sequence."""
    _skip_if_missing(split_dir)
    short = sorted(
        str(seq.relative_to(split_dir))
        for seq in split_dir.glob("*/*/*")
        if seq.is_dir()
        and len(list((seq / "images").glob("*.jpg"))) < MIN_SEQUENCE_IMAGES
    )
    assert not short, f"{len(short)} short sequence(s), e.g. {short[:3]}"


SEQ_FP_EXTRA = PROCESSED / "sequential_train_fp_extra"


@pytest.mark.parametrize(
    "other",
    [SEQ_TRAIN_VAL / "train", SEQ_TRAIN_VAL / "val", SEQ_TEST / "test"],
    ids=["train", "val", "test"],
)
def test_extra_train_fps_are_nowhere_else(other: Path) -> None:
    """Extra train false positives repeat no sequence and no image."""
    extra = SEQ_FP_EXTRA / "fp"
    _skip_if_missing(extra, other)
    for category in SEQ_CATEGORIES:
        assert not _seq_folders(extra) & _seq_folders(other / category)
        assert not _seq_images(extra) & _seq_images(other / category)


def test_extra_train_fps_are_registered_in_train() -> None:
    extra = SEQ_FP_EXTRA / "fp"
    _skip_if_missing(extra, FP_REGISTRY_PATH)
    train = {
        s["folder"]
        for s in json.loads(FP_REGISTRY_PATH.read_text())["sequences"]
        if s["split"] == "train"
    }
    assert _seq_folders(extra) <= train


# ---------------------------------------------------------------------------
# Registry-level consistency: recurring-object pinning and the test lockfile
# ---------------------------------------------------------------------------

RAW = Path(__file__).parent.parent / "data" / "raw"
LEDGER_PATH = RAW / "pyro-annotator" / "recurring_objects.json"
FP_REGISTRY_PATH = RAW / "fp" / "registry.json"
TEST_LOCKFILE_PATH = RAW / "sequential_test_lock.json"


def test_no_recurring_object_spans_splits() -> None:
    """Every ingested sequence of one artefact sits in the ledger's split."""
    _skip_if_missing(LEDGER_PATH, FP_REGISTRY_PATH)
    ledger = json.loads(LEDGER_PATH.read_text())
    registry = {
        s["folder"]: s["split"]
        for s in json.loads(FP_REGISTRY_PATH.read_text())["sequences"]
    }
    for ro_id, entry in ledger.items():
        splits = {
            registry[folder]
            for folder in entry["ingested_folders"]
            if folder in registry
        }
        assert splits <= {entry["split"]}, (
            f"{ro_id} is pinned to {entry['split']} but has sequences in {splits}"
        )


def test_lockfile_holds_every_test_fp() -> None:
    """The frozen negatives are exactly the registered test FPs long enough for
    the sequential build."""
    _skip_if_missing(TEST_LOCKFILE_PATH, FP_REGISTRY_PATH)
    folders = json.loads(TEST_LOCKFILE_PATH.read_text())["folders"]
    fp_test = {
        s["folder"]
        for s in json.loads(FP_REGISTRY_PATH.read_text())["sequences"]
        if s["split"] == "test"
        and len(list((RAW / "fp" / "data" / s["folder"] / "images").glob("*.jpg")))
        >= MIN_SEQUENCE_IMAGES
    }
    assert len(folders) == len(set(folders))
    assert set(folders) == fp_test


WF_REGISTRY_PATH = RAW / "wildfire" / "registry.json"


def _registered(pool: str) -> list[str]:
    registry = json.loads((RAW / pool / "registry.json").read_text())
    return [s["folder"] for s in registry["sequences"]]


def test_no_folder_in_both_registries() -> None:
    """A sequence is a positive or a negative, never both."""
    _skip_if_missing(WF_REGISTRY_PATH, FP_REGISTRY_PATH)
    both = set(_registered("wildfire")) & set(_registered("fp"))
    assert not both, f"{len(both)} folder(s) in both pools, e.g. {sorted(both)[:3]}"


def test_every_raw_image_is_in_one_folder_only() -> None:
    """No image content shared between registered folders, in any pool or split.

    Repeats inside one folder are allowed: the camera does send unchanged frames.
    """
    _skip_if_missing(WF_REGISTRY_PATH, FP_REGISTRY_PATH)
    folders_by_hash: dict[str, set[str]] = collections.defaultdict(set)
    for pool in ("wildfire", "fp"):
        for folder in _registered(pool):
            for img in (RAW / pool / "data" / folder / "images").glob("*.jpg"):
                digest = hashlib.md5(img.read_bytes()).hexdigest()
                folders_by_hash[digest].add(f"{pool}/{folder}")
    shared = [sorted(f) for f in folders_by_hash.values() if len(f) > 1]
    assert not shared, (
        f"{len(shared)} image(s) held by several folders, e.g. {shared[:3]}"
    )


@pytest.mark.parametrize("pool", ["wildfire", "fp"])
def test_pool_folders_are_exactly_the_registry(pool: str) -> None:
    """An unregistered folder is invisible to the builders and to the checks
    above, but add_data.py still compares new images against it."""
    _skip_if_missing(RAW / pool / "registry.json")
    on_disk = {p.name for p in (RAW / pool / "data").iterdir() if p.is_dir()}
    registered = set(_registered(pool))
    assert on_disk == registered, (
        f"{pool}: unregistered {sorted(on_disk - registered)[:3]}, "
        f"missing {sorted(registered - on_disk)[:3]}"
    )
