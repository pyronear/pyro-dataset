"""
CLI script deciding which alerts of a pyro-annotator export to import, and into
which split.

This is the half of the import that carries accumulated state, which is why it
stays a manual command rather than a DVC stage: it reads the recurring-object
ledger and writes it back, and its output depends on every import that came
before. It copies no images — `materialise_annotator_sequences.py` turns the
plan it writes into sequence folders, and that half *is* a stage.

Every smoke alert is imported; that count sets the false-positive quota, filled
one alert per recurring object walking a hard-negatives-first ranking. Splits
come from the ledger, so an artefact always lands in the split it first went to
— test included, at 80/10/10.

The plan is accumulated, not regenerated: it carries forward the folders earlier
runs decided on, so it is committed to git alongside the ledger.

See docs/specs/2026-08-13-annotator-export-sequential-import-design.md.

Usage:
    python scripts/plan_annotator_import.py
    python scripts/plan_annotator_import.py --dry-run

Arguments:
    --export-dir       Export directory holding manifest.jsonl and images/
                       (default: data/raw/pyro-annotator/export, DVC-tracked).
    --plan             Import plan to read and update
                       (default: data/raw/pyro-annotator/import_plan.json).
    --ledger           Recurring-object ledger (default: data/raw/pyro-annotator/recurring_objects.json).
    --raw-dir          Directory holding the wildfire and fp pools, whose images a
                       new alert may not repeat (default: data/raw).
    --max-per-object   Lifetime cap of sequences per recurring object (default: 1).
    --no-fp-quota      Take every new recurring object instead of capping false
                       positives at the smoke count. Safe while the builders' own
                       quotas (n_wf per split) stay well above the pinned count.
    --hard-negative-threshold  Score at or above which an object counts as fooling (default: 0.5).
    --match-iou        IoU for matching an alert to an existing recurring object (default: 0.3).
    --same-fire-window Hours within which same-view smoke alerts count as one fire (default: 12).
    --force-train      Recurring object id to force into train (repeatable).
    --random-seed      Seed for split assignment (default: 0).
    --dry-run          Print the plan without writing anything.
    -log, --loglevel   Logging level (default: info).
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

from pyro_dataset.annotator.convert import (
    alert_kind,
    camera_key,
    folder_name,
    frame_stem,
    label_lines,
)
from pyro_dataset.annotator.recurring import Ledger, assign_new_split, main_bbox
from pyro_dataset.annotator.same_fire import group_new_smoke
from pyro_dataset.annotator.select import rank_objects, select_fp
from pyro_dataset.constants import MIN_SEQUENCE_IMAGES
from pyro_dataset.ingest import file_md5, has_enough_labels


def make_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decide which pyro-annotator alerts to import, and into which split."
    )
    parser.add_argument(
        "--export-dir", type=Path, default=Path("data/raw/pyro-annotator/export")
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("data/raw/pyro-annotator/import_plan.json")
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("data/raw/pyro-annotator/recurring_objects.json"),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Holds the wildfire and fp pools, checked for images already ingested.",
    )
    parser.add_argument("--max-per-object", type=int, default=1)
    parser.add_argument(
        "--no-fp-quota",
        action="store_true",
        help="Take every new recurring object, not just as many as the smoke count.",
    )
    parser.add_argument("--hard-negative-threshold", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.3)
    parser.add_argument(
        "--same-fire-window",
        type=float,
        default=12.0,
        help="Hours within which same-view smoke alerts count as one fire.",
    )
    parser.add_argument("--force-train", action="append", default=[])
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "-log",
        "--loglevel",
        default="info",
        choices=["debug", "info", "warning", "error"],
    )
    return parser


def load_manifest(export_dir: Path) -> list[dict[str, Any]]:
    with (export_dir / "manifest.jsonl").open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_plan(path: Path) -> dict[str, dict[str, Any]]:
    """Folders decided by earlier runs: name -> kind, split, recurring object."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def materialised_frames(
    export_dir: Path, alert: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """The frames `write_sequence` keeps, by stem: per capture, the first frame
    whose image is on disk."""
    kept: dict[str, dict[str, Any]] = {}
    for obj in alert["objects"]:
        for frame in obj["frames"]:
            stem = frame_stem(alert, frame)
            if stem in kept or not frame.get("image_path"):
                continue
            if (export_dir / frame["image_path"]).is_file():
                kept[stem] = frame
    return kept


def is_ingestible(export_dir: Path, alert: dict[str, Any]) -> bool:
    """Whether the folder this alert materialises into would pass `add_data.py`.

    Labels are of the alert's own kind. Checked here rather than while copying
    so that materialisation is a total function of the plan, and so an unusable
    alert neither consumes its recurring object's one slot nor counts as smoke
    in the FP quota — a smoke lane annotated `industrial` or `other` carries no
    box at all.

    Also requires MIN_SEQUENCE_IMAGES frames: a shorter folder would pass
    `add_data.py` but never reach the sequential datasets, so for a false
    positive it would spend the object's slot on YOLO alone.
    """
    frames = materialised_frames(export_dir, alert).values()
    labelled = sum(1 for frame in frames if label_lines(alert, frame))
    return len(frames) >= MIN_SEQUENCE_IMAGES and has_enough_labels(
        labelled, len(frames)
    )


def without_known_images(
    export_dir: Path,
    alerts: list[dict[str, Any]],
    usable: list[dict[str, Any]],
    plan: dict[str, dict[str, Any]],
    pools: list[Path],
) -> list[dict[str, Any]]:
    """Drop the new alerts holding an image the pools, a planned folder or an
    earlier new alert already have.

    Overlapping platform alerts share frames, and add_data.py refuses a folder
    holding an image another folder already has. Planning such an alert would
    rematerialise it on every run and, for a false positive, burn its recurring
    object's slot on a sequence that never reaches the registry. Filtered before
    selection so the object's next-best alert gets its turn on this run, not
    the next. Among new alerts smoke wins over a false positive, and a better
    scored false positive over a worse one. Known images are the pools' and
    those of planned folders not ingested yet; only the ones sized like a new
    image are hashed.
    """
    by_name = {folder_name(alert): alert for alert in alerts}
    new = [alert for alert in usable if folder_name(alert) not in plan]
    sizes = {p.stat().st_size for alert in new for p in image_paths(export_dir, alert)}
    known = [p for pool in pools for p in pool.glob("*/images/*.jpg")]
    for name in plan:
        if name in by_name:
            known += image_paths(export_dir, by_name[name])
    seen = {file_md5(p) for p in known if p.stat().st_size in sizes}
    dropped: set[str] = set()
    for alert in sorted(
        new,
        key=lambda a: (
            alert_kind(a) != "wildfire",
            -(a.get("temporal_model_score") or -1.0),
            a["platform_alert_id"],
        ),
    ):
        name = folder_name(alert)
        frames = {file_md5(p) for p in image_paths(export_dir, alert)}
        if frames & seen:
            logging.warning(
                f"{name}: shares an image with a planned folder, not planned"
            )
            dropped.add(name)
            continue
        seen |= frames
    return [alert for alert in usable if folder_name(alert) not in dropped]


def image_paths(export_dir: Path, alert: dict[str, Any]) -> list[Path]:
    """The export images the alert's folder will hold."""
    return [
        export_dir / frame["image_path"]
        for frame in materialised_frames(export_dir, alert).values()
    ]


def apply_force_train(ledger: Ledger, ro_ids: list[str]) -> None:
    """Move named recurring objects to train, refusing any already used elsewhere.

    Forcing to train can only remove evaluation contamination, never create it —
    but only while the object has no sequences in another split.
    """
    for ro_id in ro_ids:
        entry = ledger.entries.get(ro_id)
        if entry is None:
            raise SystemExit(f"--force-train {ro_id}: unknown recurring object")
        staged = entry["ingested_folders"]
        if entry["split"] != "train" and staged:
            raise SystemExit(
                f"--force-train {ro_id}: refused, it already has "
                f"{len(staged)} sequence(s) in {entry['split']}: {', '.join(staged)}"
            )
        entry["split"] = "train"


def resolve_recurring_objects(
    fp_alerts: list[dict[str, Any]],
    ledger: Ledger,
    rng: random.Random,
    split_counts: dict[str, int],
    match_iou: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Attach every FP alert to a recurring object, minting on first sight.

    Returns the per-object ranking inputs and, for each object, its candidate
    alerts ordered best-first: highest score, then most frames.
    """
    object_meta: dict[str, dict[str, Any]] = {}
    candidates: dict[str, list[dict[str, Any]]] = {}

    for alert in fp_alerts:
        bbox = main_bbox(alert)
        if bbox is None:
            logging.warning(
                f"alert {alert['platform_alert_id']}: no usable box, not a candidate"
            )
            continue
        alert_key = f"{alert['source_api']}:{alert['platform_alert_id']}"
        camera, azimuth = camera_key(alert).rsplit("_", 1)
        ro_id = ledger.match(camera, int(azimuth), bbox, match_iou)
        if ro_id is None:
            split = assign_new_split(rng, split_counts)
            ro_id = ledger.mint(camera, int(azimuth), bbox, split, alert_key)
            split_counts[split] = split_counts.get(split, 0) + 1
        else:
            ledger.record_sighting(ro_id, bbox, alert_key)

        score = alert.get("temporal_model_score")
        meta = object_meta.setdefault(ro_id, {"score": None, "seen": 0})
        meta["seen"] = ledger.seen(ro_id)
        if score is not None and (meta["score"] is None or score > meta["score"]):
            meta["score"] = score
        candidates.setdefault(ro_id, []).append(
            {
                "alert": alert,
                "folder": folder_name(alert),
                "score": score if score is not None else -1.0,
                "frames": sum(len(obj["frames"]) for obj in alert["objects"]),
            }
        )

    for alerts in candidates.values():
        alerts.sort(
            key=lambda c: (-c["score"], -c["frames"], c["alert"]["platform_alert_id"])
        )
    return object_meta, candidates


def main() -> None:
    args = vars(make_cli_parser().parse_args())
    logging.basicConfig(level=args["loglevel"].upper())

    export_dir: Path = args["export_dir"]
    pools = [args["raw_dir"] / kind / "data" for kind in ("wildfire", "fp")]
    for pool in pools:
        if not pool.is_dir():
            raise SystemExit(f"{pool} not found, run `dvc pull {pool.parent}`")
    plan_path: Path = args["plan"]
    ledger_path: Path = args["ledger"]
    dry_run: bool = args["dry_run"]
    rng = random.Random(args["random_seed"])

    alerts = load_manifest(export_dir)
    plan = load_plan(plan_path)
    usable = []
    for alert in alerts:
        if is_ingestible(export_dir, alert):
            usable.append(alert)
        else:
            logging.warning(
                f"alert {alert['platform_alert_id']}: too few images or labelled "
                "images, not planned"
            )
    # Folder names are second-resolution, so two alerts on one camera view in
    # the same second collapse into one folder. Keep the latter, as the
    # materialiser does, before deduplicating by content: a name must stand
    # for one alert there, or dropping one of the pair would drop both.
    by_folder: dict[str, dict[str, Any]] = {}
    for alert in usable:
        name = folder_name(alert)
        if name in by_folder:
            logging.warning(
                f"{name}: alerts {by_folder[name]['platform_alert_id']} and "
                f"{alert['platform_alert_id']} share a folder name, keeping the latter"
            )
        by_folder[name] = alert
    usable = list(by_folder.values())
    usable = without_known_images(export_dir, alerts, usable, plan, pools)
    smoke = [a for a in usable if alert_kind(a) == "wildfire"]
    fp_alerts = [a for a in usable if alert_kind(a) == "fp"]

    ledger = Ledger.load(ledger_path)
    apply_force_train(ledger, args["force_train"])

    # The export is a full re-pull, so `smoke` is the cumulative total while
    # already-planned folders are kept. Discount the false positives previous
    # runs contributed, or the quota pays twice for the same smoke.
    already_ingested = sum(len(e["ingested_folders"]) for e in ledger.entries.values())
    quota = max(len(smoke) - already_ingested, 0)
    if args["no_fp_quota"]:
        # The builders rebalance per split and pin annotator FPs ahead of
        # clustering, so the import-side cap only throws annotated objects away.
        quota = sys.maxsize
    logging.info(
        f"{len(alerts)} alerts: {len(smoke)} smoke, {len(fp_alerts)} false positive; "
        f"FP quota {'none' if args['no_fp_quota'] else quota} "
        f"({already_ingested} already ingested)"
    )

    # Seed from the ledger *and* from smoke folders earlier runs planned: smoke
    # has no recurring object, so the ledger alone under-counts and the 90/10
    # balance drifts as imports accumulate. Only folders the ledger does not
    # already account for are added, or every planned false positive would be
    # counted twice — once as its object, once as its folder.
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for entry in ledger.entries.values():
        split_counts[entry["split"]] = split_counts.get(entry["split"], 0) + 1
    ledger_folders = {
        folder for e in ledger.entries.values() for folder in e["ingested_folders"]
    }
    for name, entry in plan.items():
        if name not in ledger_folders and entry["split"] in split_counts:
            split_counts[entry["split"]] += 1

    # One fire, one split: same-view smoke alerts chaining within the window
    # share a draw, inheriting from already planned smoke when the chain
    # touches any (docs/specs/2026-08-14-annotator-test-growth-design.md §6).
    planned_smoke = {
        name: entry["split"]
        for name, entry in plan.items()
        if entry["kind"] == "wildfire"
    }
    new_smoke = [
        folder_name(alert) for alert in smoke if folder_name(alert) not in plan
    ]
    smoke_splits: dict[str, str] = {}
    for group, inherited in group_new_smoke(
        new_smoke, planned_smoke, args["same_fire_window"]
    ):
        split = inherited or assign_new_split(rng, split_counts)
        for name in group:
            smoke_splits[name] = split
            split_counts[split] = split_counts.get(split, 0) + 1

    object_meta, candidates = resolve_recurring_objects(
        fp_alerts, ledger, rng, split_counts, args["match_iou"]
    )
    threshold = args["hard_negative_threshold"]
    ranked = rank_objects(object_meta, threshold=threshold)
    fooling = sum(
        1
        for ro_id in ranked
        if (object_meta[ro_id]["score"] is not None)
        and object_meta[ro_id]["score"] >= threshold
    )
    logging.info(
        f"{len(ranked)} recurring objects, {fooling} in the hard-negative bucket "
        f"(score >= {threshold})"
    )

    picked = select_fp(
        ranked=ranked,
        per_object_alerts=candidates,
        quota=quota,
        max_per_object=args["max_per_object"],
        ingested={ro_id: ledger.ingested(ro_id) for ro_id in ledger.entries},
    )
    logging.info(f"selected {len(picked)} false-positive sequences")

    chosen: list[tuple[dict[str, Any], str, str | None]] = [
        (alert, "wildfire", None) for alert in smoke
    ]
    chosen += [(entry["alert"], "fp", entry["recurring_object"]) for entry in picked]

    # Re-annotation can flip an alert between fp and wildfire after its folder
    # was planned. The plan keeps the kind the folder was registered under — the
    # registry is append-only, so moving it would leave two entries for one
    # sequence — but a sequence quietly meaning the opposite of what it did is
    # not something to swallow. Built from every alert, not just the usable
    # ones: a flip is worth reporting even when the images have since gone.
    export_kinds = {folder_name(alert): alert_kind(alert) for alert in alerts}
    flipped = {
        name
        for name, entry in plan.items()
        if export_kinds.get(name) not in (None, entry["kind"])
    }
    for name in sorted(flipped):
        logging.warning(
            f"{name}: changed kind in the export, {plan[name]['kind']} -> "
            f"{export_kinds[name]}; kept as {plan[name]['kind']}"
        )

    added = 0
    for alert, kind, ro_id in chosen:
        name = folder_name(alert)
        if name in flipped:
            # This pick is void. Recording it would claim a wildfire folder as
            # a recurring object's false positive, burning the object's
            # lifetime slot and shorting the quota, permanently and silently.
            continue
        if name not in plan:
            added += 1
            split = (
                ledger.entries[ro_id]["split"]
                if ro_id is not None
                else smoke_splits[name]
            )
            plan[name] = {"kind": kind, "split": split, "recurring_object": ro_id}
        if ro_id is not None:
            # Record even when the folder was already planned: an interrupted
            # run, or a ledger rebuilt beside a surviving plan, would otherwise
            # leave the object with nothing recorded and no way to ever record
            # it — the quota would under-count and the --force-train guard
            # would be bypassed for that object, permanently.
            ledger.record_ingested(ro_id, name)

    # The ledger is authoritative over splits, and the plan now outlives the run
    # that wrote it. Re-reading the ledger onto every entry is what makes
    # --force-train reach a folder an earlier run already planned, and what
    # stops a stale entry from putting one artefact in two splits.
    for entry in plan.values():
        ro_id = entry["recurring_object"]
        if ro_id in ledger.entries:
            entry["split"] = ledger.entries[ro_id]["split"]

    print(f"\n{'DRY RUN — ' if dry_run else ''}Annotator import plan")
    print(f"  wildfire : {len(smoke)}")
    quota_label = "no" if args["no_fp_quota"] else f"a {quota}"
    print(
        f"  fp       : {len(picked)} of {quota_label} quota, {fooling} objects fooling"
    )
    print(
        f"  splits   : train {sum(1 for e in plan.values() if e['split'] == 'train')}, "
        f"val {sum(1 for e in plan.values() if e['split'] == 'val')}, "
        f"test {sum(1 for e in plan.values() if e['split'] == 'test')}"
    )
    print(f"  planned  : {added} new folder(s), {len(plan) - added} already planned")

    if dry_run:
        print("Dry run — nothing written.")
        return

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    ledger.save(ledger_path)
    print(f"\n  plan     : {plan_path}")
    print(f"  ledger   : {ledger_path}")
    print("\nNext:")
    print("  dvc repro materialise_annotator_sequences")
    for kind in ("wildfire", "fp"):
        print(
            f"  uv run python scripts/add_data.py "
            f"--src data/interim/pyro-annotator/sequences/{kind} --type {kind} "
            f"--splits-from data/interim/pyro-annotator/sequences/splits.json"
        )
    print("  dvc repro compute_fp_embeddings")
    print("  uv run python scripts/freeze_test_selection.py")
    print("  dvc repro")
    print("  uv run python scripts/record_fp_selection.py")
    print("  dvc repro")


if __name__ == "__main__":
    sys.exit(main())
