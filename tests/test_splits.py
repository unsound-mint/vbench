import sys
from pathlib import Path

import pytest

from vbench.splits import regroup, shared_groups, source_group

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from check_splits import MANIFESTS, VAL_FRACTION, read, report  # noqa: E402


def _uav(person, action, split):
    return {"path": f"all_rgb/P{person:03d}S00G10B10H10UC022000LC021000A{action:03d}R0_08241716.avi",
            "label": f"A{action:03d}", "split": split}


def _mod(video, clip, split, label="skiing"):
    return {"path": f"dataset/{label}/{video}_{clip:02d}_b_s.mp4", "label": label, "split": split}


def test_person_in_both_splits_is_found_with_clip_counts():
    rows = [_uav(1, 0, "fit"), _uav(1, 1, "val"), _uav(1, 2, "val"), _uav(2, 0, "fit")]
    assert shared_groups("uavhuman", rows, "fit", "val") == {"001": {"fit": 1, "val": 2}}


def test_mod20_video_ids_are_not_merged_across_classes():
    rows = [_mod("top_a0", 1, "fit"), _mod("top_a0", 2, "val", label="surfing")]
    assert shared_groups("mod20", rows, "fit", "val") == {}


def test_unknown_source_is_never_reported_as_verified():
    row = {"path": "Tra/Baseball/Baseball_001 .mp4", "label": "Baseball", "split": "fit"}
    assert source_group("era", row) is None
    with pytest.raises(ValueError, match="no source information"):
        regroup("era", [row], 0.2)


def test_unrecognised_file_name_is_an_error_not_a_clean_split():
    with pytest.raises(ValueError, match="no group id"):
        source_group("mod20", {"path": "dataset/skiing/clip.mp4", "label": "skiing"})


@pytest.mark.parametrize("dataset", ["mod20", "uavhuman"])
def test_regrouped_manifest_shares_nothing_and_keeps_the_test_split(dataset):
    before = read(MANIFESTS[dataset])
    after = regroup(dataset, before, VAL_FRACTION[dataset])
    for a, b in (("fit", "val"), ("fit", "test"), ("val", "test")):
        assert not shared_groups(dataset, after, a, b)
    assert [r["path"] for r in after if r["split"] == "test"] == [r["path"] for r in before if r["split"] == "test"]
    used = [r["split"] for r in after if r["split"] in ("fit", "val")]
    assert used.count("val") / len(used) == pytest.approx(VAL_FRACTION[dataset], abs=0.01)


def test_disjoint_groups_without_usable_validation_are_not_clean(capsys):
    assert not report("uavhuman", [_uav(1, 0, "fit")])
    assert "1 classes without val clips: A000" in capsys.readouterr().out
    assert not report("uavhuman", [_uav(1, 0, "fit"), _uav(1, 1, "fit"), _uav(2, 0, "val")])
    assert report("uavhuman", [_uav(1, 0, "fit"), _uav(2, 0, "val")])
