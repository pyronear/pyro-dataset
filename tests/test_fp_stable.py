"""The train/val false positives only change where the pool changed."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pyro_dataset.fp.stable import load_recorded, stable_select

spec = importlib.util.spec_from_file_location(
    "record_fp_selection", Path("scripts/record_fp_selection.py")
)
record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(record)


def make_pool(root: Path, n: int, same_box: tuple[int, ...] = ()):
    """n sequences on one camera with disjoint boxes, except `same_box`."""
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(n, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    items = []
    for i in range(n):
        labels = root / f"s{i}" / "labels"
        labels.mkdir(parents=True)
        x = 0.5 if i in same_box else (i + 0.5) / n
        w = 0.5 / n
        y = 0.9 if i in same_box else 0.1
        (labels / "a.txt").write_text(f"99 {x} {y} {w} {w} 0.9\n")
        items.append({"sequence_folder": f"s{i}", "camera": "c"})
    return items, emb


def pick(items, emb, root, quota, recorded):
    idx = stable_select(items, emb, root, quota, recorded)
    return [items[i]["sequence_folder"] for i in idx]


def test_removing_one_pick_changes_one_pick(tmp_path):
    items, emb = make_pool(tmp_path, 40)
    first = pick(items, emb, tmp_path, 20, [])
    assert len(first) == 20
    gone = first[3]
    keep = [i for i, it in enumerate(items) if it["sequence_folder"] != gone]
    second = pick([items[i] for i in keep], emb[keep], tmp_path, 20, first)
    assert set(first) - set(second) == {gone}
    assert len(set(second)) == 20


def test_a_smaller_quota_drops_the_last_recorded(tmp_path):
    items, emb = make_pool(tmp_path, 10)
    assert pick(items, emb, tmp_path, 2, ["s5", "s1", "s7"]) == ["s5", "s1"]
    assert pick(items, emb, tmp_path, 0, ["s5"]) == []


def test_the_same_artefact_never_fills_a_slot(tmp_path):
    items, emb = make_pool(tmp_path, 6, same_box=(0, 1))
    assert set(pick(items, emb, tmp_path, 5, ["s0"])) == {"s0", "s2", "s3", "s4", "s5"}


def test_overlap_chains_count_as_one_artefact(tmp_path):
    """s0-s1 and s1-s2 overlap, s0-s2 do not: s2 is still the recorded object."""
    items, emb = make_pool(tmp_path, 5)
    for i, x in enumerate((0.50, 0.53, 0.56)):
        label = tmp_path / f"s{i}" / "labels" / "a.txt"
        label.write_text(f"99 {x} 0.8 0.2 0.2 0.9\n")
    assert set(pick(items, emb, tmp_path, 5, ["s0"])) == {"s0", "s3", "s4"}


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        load_recorded(tmp_path / "nope.json", "train")


def test_merge_keeps_the_previous_order():
    assert record.merge(["b", "gone", "a"], {"a", "b"}) == ["b", "a"]
    assert record.merge(["b"], {"a", "b", "c"})[0] == "b"


def test_record_leaves_pinned_sequences_out(tmp_path, monkeypatch):
    for split in ("train", "val"):
        meta = tmp_path / "emb" / split / "embeddings_meta.json"
        meta.parent.mkdir(parents=True)
        items = [{"sequence_folder": "s1", "image_name": "i1.jpg"}]
        meta.write_text(json.dumps({"items": items}))
        for name in ("s1", "pinned"):
            (tmp_path / "seq" / split / "fp" / name).mkdir(parents=True)
        images = tmp_path / "yolo" / "images" / split
        images.mkdir(parents=True)
        for name in ("i1.jpg", "pinned.jpg"):
            (images / name).touch()
    argv = f"x --embeddings-dir {tmp_path}/emb --sequential {tmp_path}/seq"
    argv += f" --yolo {tmp_path}/yolo --output-dir {tmp_path}"
    monkeypatch.setattr(sys, "argv", argv.split())
    record.main()
    for name in ("sequential", "yolo"):
        path = tmp_path / f"{name}_fp_selection.json"
        assert json.loads(path.read_text()) == {"train": ["s1"], "val": ["s1"]}
