"""Choose configurations by an accuracy floor and resource cost, without hiding uncertainty.

Instead of one composite score, a floor says how accurate a configuration must
be, and the costs of those that reach it are compared one by one. Differences
inside the measurement spread are reported as indeterminate, not as a win.
"""

import math
from collections import defaultdict

COSTS = ("infer_j_per_clip", "train_kwh", "train_min", "peak_mem_mib")
PER_FIT_CLIP = ("train_kwh", "train_min")  # grow with the training set, so compared per clip
Z95 = 1.959964


def config(row: dict) -> tuple[str, str, str]:
    return row["model"], row["method"], row["precision"]


def wilson(accuracy_pct: float, n: int) -> tuple[float, float]:
    """95 % Wilson interval, in percent, for an accuracy measured on `n` clips.

    It covers clip sampling only, as if clips were independent. Clips of one
    source video are not, and the seed adds more, so the real interval is wider.
    """
    p = accuracy_pct / 100
    d = 1 + Z95**2 / n
    mid = (p + Z95**2 / (2 * n)) / d
    half = Z95 / d * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2))
    return 100 * (mid - half), 100 * (mid + half)


def floor_status(accuracy_pct: float, n: int, floor: float) -> str:
    """`clear` if the whole interval is at or above the floor, `below` if the
    measured value misses it, otherwise `unresolved`."""
    if accuracy_pct < floor:
        return "below"
    return "clear" if wilson(accuracy_pct, n)[0] >= floor else "unresolved"


def rerun_spread(datasets: list[tuple[list[dict], int]]) -> dict[str, float]:
    """Relative spread of each cost between runs of one configuration on several datasets.

    `datasets` holds (rows, number of fit clips). The same model, method and
    precision does the same work per clip on every dataset (only the size of the
    classification head differs), so its per-clip costs should agree. Returns
    the 90th percentile over configurations of (max - min) / min.
    """
    seen = {c: defaultdict(list) for c in COSTS}
    for rows, n_fit in datasets:
        for r in rows:
            for c in COSTS:
                seen[c][config(r)].append(r[c] / (n_fit if c in PER_FIT_CLIP else 1))
    out = {}
    for c, by_config in seen.items():
        spreads = sorted((max(v) - min(v)) / min(v) for v in by_config.values() if len(v) > 1)
        if not spreads:
            raise ValueError("no configuration was measured on more than one dataset")
        out[c] = spreads[math.ceil(0.9 * len(spreads)) - 1]
    return out


def cheapest(rows: list[dict], cost: str, tolerance: float) -> list[dict]:
    """The lowest-cost row, followed by every row within `tolerance` of it.

    More than one row means the choice is indeterminate.
    """
    ranked = sorted(rows, key=lambda r: r[cost])
    return [r for r in ranked if r[cost] <= ranked[0][cost] * (1 + tolerance)]


def dominated(row: dict, other: dict, tolerance: dict[str, float]) -> bool:
    """True if `other` is at least as good everywhere and cheaper in some cost by more than the spread."""
    return (other["top1"] >= row["top1"] and all(other[c] <= row[c] for c in COSTS)
            and any(row[c] > other[c] * (1 + tolerance[c]) for c in COSTS))


def pareto(rows: list[dict], tolerance: dict[str, float]) -> list[dict]:
    """Rows that no other row dominates, most accurate first."""
    return sorted((r for r in rows if not any(dominated(r, o, tolerance) for o in rows)),
                  key=lambda r: (-r["top1"], r["infer_j_per_clip"]))
