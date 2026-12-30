"""GPU energy via NVML: the driver's energy counter, or integrated power samples where it is missing."""

import threading
import time
from contextlib import contextmanager

import numpy as np
import pynvml

# Polling interval, not the resolution of the readings: NVML refreshes both the
# power reading and the energy counter on its own, slower schedule (the power
# reading about every 0.5 s on the RTX 4070 Laptop).
SAMPLE_INTERVAL_S = 0.02

COUNTER = "energy_counter"
SAMPLES = "power_samples"


def trapezoid_energy_j(times_s: list[float], power_w: list[float]) -> float:
    """Energy in joules from consecutive (time, power) samples."""
    return sum(
        (times_s[i] - times_s[i - 1]) * (power_w[i] + power_w[i - 1]) / 2
        for i in range(1, len(times_s))
    )


class PowerMeter:
    """Polls the GPU's energy counter and board power in a background thread while the context is open.

    nvmlDeviceGetPowerUsage returns a 1 s average on Ampere (except GA100) and
    newer GPUs, so a window that starts right after a phase with different power
    includes part of that phase. The energy counter has no such averaging, so it
    is used when the GPU has one; `method` says which of the two applies.
    """

    def __init__(self, device_index: int = 0, interval_s: float = SAMPLE_INTERVAL_S, poll_power: bool = True):
        self.device_index = device_index
        self.interval_s = interval_s
        self.poll_power = poll_power
        self.times_s: list[float] = []
        self.power_w: list[float] = []
        # (time, joules) at each observed counter refresh. The reading at entry is
        # left out: it is as old as the last refresh, which happened at an unknown time.
        self.refreshes: list[tuple[float, float]] = []
        self._last_mj: int | None = None  # None: this GPU has no energy counter
        self._handle = None
        self._error: Exception | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_counter(self) -> None:
        try:
            self._last_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
        except (pynvml.NVMLError_NotSupported, pynvml.NVMLError_FunctionNotFound):
            self._last_mj = None

    def _sample(self) -> None:
        if self._last_mj is not None:
            now = time.perf_counter()
            mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            if mj != self._last_mj:
                self._last_mj = mj
                self.refreshes.append((now, mj / 1000))
        if self.poll_power:
            self.times_s.append(time.perf_counter())
            self.power_w.append(pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000)

    def _run(self) -> None:
        next_tick = time.perf_counter()
        try:
            while not self._stop.is_set():
                self._sample()
                next_tick += self.interval_s
                self._stop.wait(max(0.0, next_tick - time.perf_counter()))
        except Exception as e:  # raised again in __exit__; a dead sampler would give wrong energies
            self._error = e

    def __enter__(self) -> "PowerMeter":
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._open_counter()
        self.start_s = self.stop_s = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, *exc) -> None:
        self._stop.set()
        self._thread.join()
        try:
            if self._error is None:
                # Closing sample, so the window ends at the context exit rather than up
                # to one interval earlier.
                self._sample()
            elif exc_type is None:
                raise self._error
        finally:
            self.stop_s = time.perf_counter()
            pynvml.nvmlShutdown()

    @property
    def method(self) -> str:
        """COUNTER once the counter has refreshed twice, else SAMPLES (no counter, or one that stands still)."""
        return COUNTER if len(self.refreshes) >= 2 else SAMPLES

    def energy_between(self, t0: float, t1: float) -> float:
        """GPU energy in joules between two time.perf_counter() readings."""
        if self.method == SAMPLES:
            return self.sampled_energy_between(t0, t1)
        t, joules = np.array(self.refreshes[:]).T
        return self._counter_at(t1, t, joules) - self._counter_at(t0, t, joules)

    @staticmethod
    def _counter_at(at: float, t: np.ndarray, joules: np.ndarray) -> float:
        # Linear between refreshes. Before the first and after the last one, the
        # nearest interval's power is assumed to continue.
        i = int(np.clip(np.searchsorted(t, at), 1, len(t) - 1))
        watts = (joules[i] - joules[i - 1]) / (t[i] - t[i - 1])
        return float(joules[i - 1] + watts * (at - t[i - 1]))

    def sampled_energy_between(self, t0: float, t1: float) -> float:
        """The same window from integrated power samples, whichever method applies."""
        # The sampler thread appends time then power, so a read can catch one more time than power.
        n = min(len(self.times_s), len(self.power_w))
        t, p = np.array(self.times_s[:n]), np.array(self.power_w[:n])
        grid = np.concatenate([[t0], t[(t > t0) & (t < t1)], [t1]])
        return float(np.trapezoid(np.interp(grid, t, p), grid))

    @property
    def energy_j(self) -> float:
        if self.method == SAMPLES:
            return trapezoid_energy_j(self.times_s, self.power_w)
        return self.energy_between(self.start_s, self.stop_s)

    @property
    def mean_power_w(self) -> float:
        if self.method == SAMPLES:
            return self.sampled_mean_power_w
        return self.energy_j / self.duration_s

    @property
    def sampled_mean_power_w(self) -> float:
        return sum(self.power_w) / len(self.power_w)

    @property
    def duration_s(self) -> float:
        return self.stop_s - self.start_s


@contextmanager
def measure_energy(device_index: int = 0):
    with PowerMeter(device_index) as meter:
        yield meter
