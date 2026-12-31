"""PowerMeter against a fake NVML that behaves like the documented one.

The numbers are invented to exercise the arithmetic; none is a measurement.
"""

import sys
from pathlib import Path

import pynvml
import pytest

from vbench import power
from vbench.power import COUNTER, SAMPLES, PowerMeter

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import check_energy_counter as check  # noqa: E402


class FakeGpu:
    """Virtual clock, a stepwise power trace, a 1 s averaged power reading and an energy counter."""

    def __init__(self, monkeypatch, steps, counter_refresh_s=0.1, average_s=1.0, counter="ok"):
        self.now = 100.0
        self.steps = [(100.0 + t, w) for t, w in steps]  # (start, watts); the first also holds before it
        self.refresh, self.average, self.counter = counter_refresh_s, average_s, counter
        for name in ("nvmlInit", "nvmlShutdown"):
            monkeypatch.setattr(power.pynvml, name, lambda: None)
        monkeypatch.setattr(power.pynvml, "nvmlDeviceGetHandleByIndex", lambda i: "gpu")
        monkeypatch.setattr(power.pynvml, "nvmlDeviceGetPowerUsage", self.power_mw)
        monkeypatch.setattr(power.pynvml, "nvmlDeviceGetTotalEnergyConsumption", self.energy_mj)
        monkeypatch.setattr(power.time, "perf_counter", lambda: self.now)

    def true_j(self, t0, t1):
        starts = [float("-inf")] + [t for t, _ in self.steps[1:]]
        ends = [t for t, _ in self.steps[1:]] + [float("inf")]
        return sum(w * max(0.0, min(t1, e) - max(t0, s)) for (_, w), s, e in zip(self.steps, starts, ends, strict=True))

    def power_mw(self, handle):
        return round(1000 * self.true_j(self.now - self.average, self.now) / self.average)

    def energy_mj(self, handle):
        if self.counter == "missing":
            raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)
        if self.counter == "stuck":
            return 5
        refreshed = self.now // self.refresh * self.refresh
        if isinstance(self.counter, float):  # counts this many watts whatever the GPU draws
            return round(1000 * self.counter * refreshed)
        return round(1000 * self.true_j(0.0, refreshed))

    def poll(self, meter, seconds):
        """What the sampler thread does, on the virtual clock."""
        end = self.now + seconds
        while self.now < end - 1e-9:
            meter._sample()
            self.now += power.SAMPLE_INTERVAL_S


def open_meter(gpu):
    meter = PowerMeter()
    meter._handle = "gpu"
    meter._open_counter()
    meter.start_s = gpu.now
    return meter


@pytest.mark.parametrize("refresh_s", [0.02, 0.1, 0.5])
def test_counter_window_excludes_the_previous_phase(monkeypatch, refresh_s):
    # 80 W training, then a 40 W validation pass: the averaged reading charges
    # about 0.5 s of the 40 W difference to validation, the counter does not.
    gpu = FakeGpu(monkeypatch, [(0, 80.0), (5, 40.0)], counter_refresh_s=refresh_s)
    meter = open_meter(gpu)
    gpu.poll(meter, 5)
    v0 = gpu.now
    gpu.poll(meter, 3)
    v1 = gpu.now
    assert meter.method == COUNTER
    assert meter.energy_between(v0, v1) == pytest.approx(120.0, abs=2.0)
    assert meter.sampled_energy_between(v0, v1) == pytest.approx(140.0, abs=2.0)


def test_window_ending_between_refreshes_is_not_truncated(monkeypatch):
    # Differencing raw counter values here would lose up to 0.5 s of 60 W.
    gpu = FakeGpu(monkeypatch, [(0, 60.0)], counter_refresh_s=0.5)
    meter = open_meter(gpu)
    gpu.poll(meter, 0.2)
    t0 = gpu.now
    gpu.poll(meter, 2.24)
    assert meter.energy_between(t0, gpu.now) == pytest.approx(60 * 2.24, rel=0.03)


@pytest.mark.parametrize(("counter", "reason"), [("missing", "not supported"), ("stuck", "did not advance")])
def test_falls_back_to_power_samples(monkeypatch, counter, reason):
    gpu = FakeGpu(monkeypatch, [(0, 50.0)], counter=counter)
    meter = open_meter(gpu)
    gpu.poll(meter, 2)
    assert meter.method == SAMPLES
    assert reason in meter.counter_rejected
    assert meter.energy_between(100.5, 101.5) == pytest.approx(50.0)
    assert meter.mean_power_w == pytest.approx(50.0)


# Readings of an RTX 5070 Laptop GPU, driver 620.85.02: idle, load, load without power polling
# (its sampled power was not recorded, so the load value stands in).
@pytest.mark.parametrize(("sampled_w", "counter_w"), [(6.98, 5487.74), (41.99, 1443.01), (41.99, 2922.05)])
@pytest.mark.parametrize("seconds", [0.5, 12])
def test_rejects_the_counter_seen_on_an_rtx_5070_laptop(monkeypatch, sampled_w, counter_w, seconds):
    gpu = FakeGpu(monkeypatch, [(0, sampled_w)], counter=counter_w)
    meter = open_meter(gpu)
    gpu.poll(meter, seconds)
    meter.stop_s = gpu.now
    assert meter.method == SAMPLES
    assert f"{sampled_w:.1f} W" in meter.counter_rejected
    assert meter.energy_j == pytest.approx(sampled_w * seconds, rel=0.05)


def test_rejects_a_counter_that_is_off_by_a_fifth_over_a_long_window(monkeypatch):
    gpu = FakeGpu(monkeypatch, [(0, 80.0)], counter=64.0)
    meter = open_meter(gpu)
    gpu.poll(meter, 60)
    assert meter.method == SAMPLES


@pytest.mark.parametrize("seconds", [0.5, 2, 12])
def test_keeps_a_good_counter_when_the_load_starts_or_stops(monkeypatch, seconds):
    for before, during in ((10.0, 80.0), (80.0, 10.0)):
        gpu = FakeGpu(monkeypatch, [(0, before), (0.1, during)])
        meter = open_meter(gpu)
        gpu.poll(meter, seconds)
        assert meter.counter_rejected is None


def _patch_nvml(monkeypatch, power_mw, energy_mj):
    for name in ("nvmlInit", "nvmlShutdown"):
        monkeypatch.setattr(power.pynvml, name, lambda: None)
    monkeypatch.setattr(power.pynvml, "nvmlDeviceGetHandleByIndex", lambda i: "gpu")
    monkeypatch.setattr(power.pynvml, "nvmlDeviceGetPowerUsage", power_mw)
    monkeypatch.setattr(power.pynvml, "nvmlDeviceGetTotalEnergyConsumption", energy_mj)


def _unsupported(handle):
    raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)


def test_takes_closing_sample(monkeypatch):
    _patch_nvml(monkeypatch, lambda h: 10_000, _unsupported)
    with PowerMeter(interval_s=10.0) as meter:  # sampler takes only its opening sample
        pass
    assert len(meter.times_s) == len(meter.power_w) == 2
    assert meter.times_s[1] >= meter.times_s[0]
    assert meter.mean_power_w == pytest.approx(10.0)


def test_sampler_failure_is_raised_not_hidden(monkeypatch):
    def lost(handle):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_GPU_IS_LOST)

    _patch_nvml(monkeypatch, lost, _unsupported)
    with pytest.raises(pynvml.NVMLError):
        with PowerMeter():
            pass


GOOD = {"idle_sampled_w": 10.0, "load_sampled_w": 80.0, "load_counter_w": 81.0,
        "load_counter_unpolled_w": 80.5, "sampled_lag_s": 0.7, "counter_lag_s": 0.1}


def test_check_accepts_a_consistent_counter():
    assert check.problems(GOOD) == []


@pytest.mark.parametrize("change", [
    {"load_counter_w": 45.0, "load_counter_unpolled_w": 45.0}, {"load_counter_unpolled_w": 60.0},
    {"counter_lag_s": 0.65}, {"load_sampled_w": 12.0},
])
def test_check_rejects_an_inconsistent_counter(change):
    assert len(check.problems({**GOOD, **change})) == 1


def test_check_separates_an_averaged_reading_from_the_counter(monkeypatch):
    gpu = FakeGpu(monkeypatch, [(0, 10.0), (4, 80.0)])
    active = []

    def wait(seconds):
        gpu.poll(active[-1], seconds)

    class Meter(PowerMeter):
        def __enter__(self):
            self._handle = "gpu"
            self._open_counter()
            self.start_s = gpu.now
            active.append(self)
            return self

        def __exit__(self, *exc):
            self.stop_s = gpu.now

    monkeypatch.setattr(check, "PowerMeter", Meter)
    monkeypatch.setattr(check.time, "sleep", wait)
    m = check.measure(wait, idle_s=4, ramp_s=3, steady_s=5)
    assert m["load_counter_w"] == pytest.approx(80.0, rel=0.02)
    assert m["sampled_lag_s"] == pytest.approx(0.5, abs=0.05)
    assert m["counter_lag_s"] == pytest.approx(0.0, abs=0.05)
    assert check.problems(m) == []
