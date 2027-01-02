"""Which clips come from the same person or source video, and do splits share them.

A group id is only as good as its source:

- `uavhuman`: documented. File names start with the dataset's own person id.
- `mod20`: inferred. File names look like `<video>_<clip no>_<viewpoint>_<x>`,
  and the part before the clip number is taken as the source video. The authors
  do not document this, so an overlap found here is likely but not proven, and
  finding none would not prove a clean split.
- `era`: unknown. File names carry no source, so nothing can be checked.
"""

import random
import re
from collections import Counter, defaultdict

EVIDENCE = {"uavhuman": "documented", "mod20": "inferred", "era": "unknown"}
_UAV_PERSON = re.compile(r"P(\d{3})S\d")
_MOD20_VIDEO = re.compile(r"(.+?)_\d+_[a-z]_[a-z]\b")


def source_group(dataset: str, row: dict) -> str | None:
    """Person (uavhuman) or inferred source video (mod20) of a manifest row; None if unknown."""
    if EVIDENCE[dataset] == "unknown":
        return None
    name = row["path"].rsplit("/", 1)[-1]
    m = (_UAV_PERSON if dataset == "uavhuman" else _MOD20_VIDEO).match(name)
    if not m:
        raise ValueError(f"no group id in {name!r}")
    # MOD20 video ids are abbreviations, so the same one in two classes may be two videos.
    return m[1] if dataset == "uavhuman" else f"{row['label']}/{m[1]}"


def shared_groups(dataset: str, rows: list[dict], a: str, b: str) -> dict[str, Counter]:
    """Groups with clips in both splits, with their clip count per split."""
    groups = defaultdict(Counter)
    for r in rows:
        groups[source_group(dataset, r)][r["split"]] += 1
    return {g: c for g, c in groups.items() if g is not None and c[a] and c[b]}


def missing_classes(rows: list[dict], split: str) -> list[str]:
    """Classes of the manifest that have no clip in `split`."""
    return sorted({r["label"] for r in rows} - {r["label"] for r in rows if r["split"] == split})


def regroup(dataset: str, rows: list[dict], val_fraction: float, seed: int = 17) -> list[dict]:
    """Copy of `rows` with fit/val reassigned so that no group is in both.

    The official test clips keep their split. Training clips whose group also
    appears in the test split become `excluded`, so they are neither trained on
    nor used for selection. uavhuman holds out whole people across all classes;
    mod20 holds out whole videos within each class.
    """
    if EVIDENCE[dataset] == "unknown":
        raise ValueError(f"{dataset} has no source information to group by")
    rows = [dict(r) for r in rows]
    test = {source_group(dataset, r) for r in rows if r["split"] == "test"}
    strata = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = source_group(dataset, r)
        if r["split"] == "test":
            continue
        if g in test:
            r["split"] = "excluded"
            continue
        r["split"] = "fit"
        strata["all" if dataset == "uavhuman" else r["label"]][g].append(r)
    rng = random.Random(seed)
    for stratum in sorted(strata):
        groups = strata[stratum]
        names = sorted(groups)
        rng.shuffle(names)
        target = val_fraction * sum(map(len, groups.values()))
        held = 0
        for g in names:
            # Take a group only if that brings the held-out count closer to the target.
            if abs(held + len(groups[g]) - target) < abs(held - target):
                held += len(groups[g])
                for r in groups[g]:
                    r["split"] = "val"
    return rows
