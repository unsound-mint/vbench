import json
import sys
from pathlib import Path

import pytest

from vbench.decision import COSTS, cheapest, floor_status, pareto, rerun_spread, wilson

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import decision_report  # noqa: E402
import summarize  # noqa: E402

NO_SPREAD = dict.fromkeys(COSTS, 0.0)


def _row(model="m", top1=95.0, **costs):
    return {"model": model, "method": "lora", "precision": "bf16", "top1": top1, **dict.fromkeys(COSTS, 10.0), **costs}


def test_wilson_matches_reference_value():
    # 81 of 263: the worked example in Newcombe (1998), Table I
    lo, hi = wilson(100 * 81 / 263, 263)
    assert (round(lo, 2), round(hi, 2)) == (25.53, 36.62)


def test_floor_is_unresolved_when_the_interval_crosses_it():
    assert floor_status(95.09, 326, 95) == "unresolved"
    assert floor_status(98.47, 326, 95) == "clear"
    assert floor_status(94.79, 326, 95) == "below"


def test_near_tie_keeps_every_candidate():
    rows = [_row("a", infer_j_per_clip=3.69), _row("b", infer_j_per_clip=3.84), _row("c", infer_j_per_clip=4.57)]
    assert [r["model"] for r in cheapest(rows, "infer_j_per_clip", 0.149)] == ["a", "b"]


def test_pareto_drops_a_worse_row_but_not_one_within_the_spread():
    good = _row("good")
    worse, close = _row("worse", train_kwh=13.0), _row("close", train_kwh=10.5)
    tolerance = dict.fromkeys(COSTS, 0.1)
    assert [r["model"] for r in pareto([good, worse, close], tolerance)] == ["good", "close"]
    assert {r["model"] for r in pareto([good, _row("accurate", top1=98.0, train_kwh=50.0)], NO_SPREAD)} == {"good", "accurate"}


def test_rerun_spread_compares_training_cost_per_clip():
    small, large = _row(train_kwh=1.0, infer_j_per_clip=10.0), _row(train_kwh=10.0, infer_j_per_clip=12.0)
    spread = rerun_spread([([small], 100), ([large], 1000)])
    assert spread["train_kwh"] == pytest.approx(0)
    assert spread["infer_j_per_clip"] == pytest.approx(0.2)


def _through_csv(tmp_path, *methods):
    """Run JSONs with the given `energy_method` records -> summarize.py's CSV -> decision_report rows."""
    runs, results = tmp_path / "runs", tmp_path / "results"
    runs.mkdir()
    for i, method in enumerate(methods):
        run = {"status": "ok", "hardware": {}, "trainable_m": 1, "validation": {"top1": 95.0, "macro_f1": 95.0},
               "config": {"model": f"m{i}", "method": "lora", "precision": "bf16", "epochs": 3, "run_id": f"r{i}"},
               "adaptation": {"train_time_min": 1, "peak_train_mem_mib": 1, "train_energy_kwh": 1},
               "deployment": {"latency_ms": 1, "energy_j_per_clip": 1, "val_pass_energy_j": 1},
               "netscore": {"NS_E": 1, "NS_M": 1, "NS_hash": 1}}
        (runs / f"r{i}.json").write_text(json.dumps(run | ({"energy_method": method} if method else {})))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(summarize, "DATASETS", {"mod20": {"out_dir": runs}})
        m.setattr(summarize, "OUT", results)
        m.setattr(sys, "argv", ["summarize.py", "3", "mod20"])
        summarize.main()
    return decision_report.load(results / "mod20_runs.csv")


SAMPLES, COUNTER = "power_samples", "energy_counter"


@pytest.mark.parametrize("methods", [
    ({"phases": SAMPLES, "inference": COUNTER}, {"phases": COUNTER, "inference": SAMPLES}),
    ({"phases": SAMPLES, "inference": SAMPLES}, {"phases": SAMPLES, "inference": COUNTER}),
    (None, {"phases": COUNTER, "inference": COUNTER}),
    ({"phases": SAMPLES}, {"phases": SAMPLES}),
], ids=["swapped", "inference differs", "old run against counter", "inference not recorded"])
def test_energies_measured_differently_are_refused(tmp_path, methods):
    with pytest.raises(ValueError, match="different or unknown energy methods"):
        decision_report.require_one_energy_method(_through_csv(tmp_path, *methods))


@pytest.mark.parametrize("methods", [
    ({"phases": COUNTER, "inference": COUNTER},) * 2,
    ({"phases": SAMPLES, "inference": COUNTER},) * 2,  # differs inside a run, but each cost has one method
    (None, {"phases": SAMPLES, "inference": SAMPLES}),
], ids=["counter", "same mix", "old run against samples"])
def test_energies_measured_the_same_way_are_accepted(tmp_path, methods):
    decision_report.require_one_energy_method(_through_csv(tmp_path, *methods))


def test_published_files_count_as_power_samples_but_an_empty_value_does_not():
    decision_report.require_one_energy_method([_row(), _row()])
    with pytest.raises(ValueError, match="unknown"):
        decision_report.require_one_energy_method([_row() | {"phase_energy_method": "", "infer_energy_method": SAMPLES}])


def test_validation_without_a_class_is_refused(tmp_path, monkeypatch):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "x.csv").write_text("label,split\na,fit\na,val\nb,fit\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="no validation clips for b"):
        decision_report.split_sizes("x")


def test_test_split_runs_never_enter_the_selection_rows(tmp_path):
    config = {"model": "m", "method": "lora", "precision": "bf16", "epochs": 3, "seed": 17, "run_id": "r", "test": True}
    (tmp_path / "r.json").write_text(json.dumps({
        "status": "ok", "config": config, "hardware": {}, "validation": {"top1": 95.0},
        "test": {"top1": 90.0, "macro_f1": 90.0}, "netscore": {"NS_hash": 60.0},
        "adaptation": {"train_time_min": 1, "peak_train_mem_mib": 1, "train_energy_kwh": 1}}))
    rows, confirm, _ = summarize.load(tmp_path, 3)
    assert rows == []
    assert len(confirm) == 1


def test_committed_report_matches_the_committed_runs(tmp_path, monkeypatch):
    committed = Path("results/mod20_decision.md").read_text()
    for f in Path("results").glob("*_runs.csv"):
        (tmp_path / f.name).write_text(f.read_text())
    monkeypatch.setattr(decision_report, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["decision_report.py"])
    decision_report.main()
    assert (tmp_path / "mod20_decision.md").read_text() == committed
