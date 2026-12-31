"""Check the GPU's energy counter against its power reading on this machine (about 50 s).

Usage: uv run python scripts/check_energy_counter.py

Close other GPU programs first. Under steady load the counter and the power
reading must give the same mean power, with and without power polling. When the
load starts, the counter must rise earlier than the power reading, which NVIDIA
averages over 1 s on Ampere and newer GPUs. Agreement between the two does not
show how accurate the GPU's power sensor itself is.
"""

import statistics
import sys
import time
from collections.abc import Callable

from vbench.power import PowerMeter

IDLE_S = 8.0
RAMP_S = 5.0
STEADY_S = 15.0
TOLERANCE = 0.05
MIN_LAG_GAIN_S = 0.25  # a 1 s trailing average lags a step by 0.5 s


def gpu_load() -> Callable[[float], None]:
    """A function that keeps the GPU busy for the given number of seconds."""
    import torch

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    def busy(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            for _ in range(4):
                a @ a
            torch.cuda.synchronize()

    return busy


def measure(busy: Callable[[float], None], idle_s=IDLE_S, ramp_s=RAMP_S, steady_s=STEADY_S) -> dict | None:
    """Raw mean powers and lags of both readings; None when there is no counter that advances."""
    with PowerMeter() as meter:
        time.sleep(idle_s)
        t0 = time.perf_counter()
        busy(ramp_s)
        t1 = time.perf_counter()
        busy(steady_s)
        t2 = time.perf_counter()
    if len(meter.refreshes) < 2:
        return None
    with PowerMeter(poll_power=False) as unpolled:
        busy(steady_s)

    idle_from = meter.start_s + idle_s / 2
    idle_w = meter.sampled_energy_between(idle_from, t0) / (t0 - idle_from)
    out = {
        "idle_sampled_w": idle_w,
        "idle_counter_w": meter.counter_energy_between(idle_from, t0) / (t0 - idle_from),
        "load_sampled_w": meter.sampled_energy_between(t1, t2) / (t2 - t1),
        "load_counter_w": meter.counter_energy_between(t1, t2) / (t2 - t1),
        "load_counter_unpolled_w": unpolled.mean_power_w,
        "refresh_ms": 1000 * statistics.median(
            b[0] - a[0] for a, b in zip(meter.refreshes, meter.refreshes[1:], strict=False)),
    }
    # Energy missing from the ramp compared with full load from t0, as seconds of delay.
    for name, energy in (("sampled", meter.sampled_energy_between), ("counter", meter.counter_energy_between)):
        load_w = out[f"load_{name}_w"]
        out[f"{name}_lag_s"] = (load_w * (t1 - t0) - energy(t0, t1)) / max(load_w - idle_w, 1e-9)
    out["vbench_uses"] = meter.method
    out["counter_rejected"] = meter.counter_rejected
    return out


def problems(m: dict) -> list[str]:
    """Reasons not to trust the counter; empty when it passes."""
    found = []
    if m["load_sampled_w"] < 2 * m["idle_sampled_w"]:
        return ["the load barely raised GPU power, so this run shows nothing; close other GPU programs and retry"]
    if abs(m["load_counter_w"] / m["load_sampled_w"] - 1) > TOLERANCE:
        found.append("the counter and the power reading disagree by more than 5% under steady load")
    if abs(m["load_counter_unpolled_w"] / m["load_counter_w"] - 1) > TOLERANCE:
        found.append("the counter changes by more than 5% when power is not polled")
    if m["sampled_lag_s"] - m["counter_lag_s"] < MIN_LAG_GAIN_S:
        found.append("the counter does not react faster than the power reading, so it brings no benefit here")
    return found


def main() -> int:
    m = measure(gpu_load())
    if m is None:
        print("NO COUNTER: this GPU has no working energy counter; vbench uses power samples")
        return 1
    for key, value in m.items():
        print(f"{key:24} {value:8.2f}" if isinstance(value, float) else f"{key:24} {value}")
    found = problems(m)
    print("\n".join(f"FAIL: {p}" for p in found) or "PASS: the energy counter is consistent on this GPU")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
