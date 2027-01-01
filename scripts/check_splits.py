"""Report people or source videos shared between the splits of a manifest.

Usage: check_splits.py [dataset ...] [--strict]
       check_splits.py mod20|uavhuman --write-disjoint OUT.csv

--strict exits with 1 if any split pair shares a group or cannot be checked.
--write-disjoint writes a regrouped manifest to a new file. Results measured on
it are not comparable with the published ones, which use the committed manifests.
"""

import argparse
import csv
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from vbench.splits import EVIDENCE, regroup, shared_groups

MANIFESTS = {"mod20": Path("manifests/mod20_split.csv"), "uavhuman": Path("manifests/uavhuman_csv1_split.csv"),
             "era": Path("manifests/era_split.csv")}
VAL_FRACTION = {"mod20": 0.2, "uavhuman": 3512 / 16285}  # as in the manifest scripts
SPLITS = ("fit", "val", "test")


def read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def report(dataset: str, rows: list[dict]) -> bool:
    """Print every split pair; True only if all of them were checked and share nothing."""
    counts = Counter(r["split"] for r in rows)
    print(f"{dataset}: {dict(counts)}, group ids {EVIDENCE[dataset]}")
    if EVIDENCE[dataset] == "unknown":
        print("  not checked: file names carry no source")
        return False
    clean = True
    for a, b in combinations([s for s in SPLITS if counts[s]], 2):
        shared = shared_groups(dataset, rows, a, b)
        clean &= not shared
        print(f"  {a}/{b}: {len(shared)} shared groups"
              + (f" ({sum(c[a] for c in shared.values())} {a} clips, {sum(c[b] for c in shared.values())} {b} clips)"
                 if shared else ""))
    if missing := sorted({r["label"] for r in rows} - {r["label"] for r in rows if r["split"] == "val"}):
        print(f"  no validation clips for: {', '.join(missing)}")
    return clean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(MANIFESTS))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--write-disjoint", type=Path)
    a = ap.parse_args()
    if unknown := set(a.datasets) - set(MANIFESTS):
        ap.error(f"unknown dataset: {', '.join(sorted(unknown))}")
    if a.write_disjoint:
        if len(a.datasets) != 1 or a.datasets[0] not in VAL_FRACTION:
            ap.error("--write-disjoint needs exactly one of: " + ", ".join(VAL_FRACTION))
        if a.write_disjoint.exists():
            ap.error(f"{a.write_disjoint} exists")
        dataset = a.datasets[0]
        rows = regroup(dataset, read(MANIFESTS[dataset]), VAL_FRACTION[dataset])
        with a.write_disjoint.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        clean = report(dataset, rows)
    else:
        clean = all([report(d, read(MANIFESTS[d])) for d in a.datasets])
    sys.exit(1 if a.strict and not clean else 0)


if __name__ == "__main__":
    main()
