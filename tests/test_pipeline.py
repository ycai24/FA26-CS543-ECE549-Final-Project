import json

import cv2
import numpy as np

from changedet import pipeline
from changedet.datasets import Sample
from changedet.evaluate import evaluate
from changedet.metrics import otsu_threshold


def test_pair_pipeline_saves_valid_outputs(tmp_path, monkeypatch):
    ref = np.full((80, 100, 3), 70, np.uint8)
    tgt = ref.copy()
    tgt[25:55, 35:65] = 220
    monkeypatch.setitem(pipeline.REGISTRATIONS, "cascade_ecc", lambda *a: (np.eye(3), {"status": "ok"}))
    out = tmp_path / "pair"
    report = pipeline.run(ref, tgt, out, detector="absdiff", threshold=0.2)
    assert not report["registration_failed"]
    assert report["changed_pixels"] > 500
    assert np.load(out / "score.npy").shape == ref.shape[:2]
    boxes = json.loads((out / "boxes.json").read_text())
    assert boxes["merged_boxes"] == [[35.0, 25.0, 65.0, 55.0]]
    assert (out / "boxes.png").is_file()
    assert (out / "outlines.png").is_file()
    outlines = json.loads((out / "outlines.json").read_text())
    assert len(outlines["regions"]) == 1
    assert report["outline_regions"] == 1
    mask = cv2.imread(str(out / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    valid = cv2.imread(str(out / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    assert not mask[~valid].any()
    assert json.loads((out / "report.json").read_text())["detector"] == "absdiff"


def test_failed_pair_does_not_invent_an_alignment(tmp_path, monkeypatch):
    ref = np.full((30, 40, 3), 70, np.uint8)
    monkeypatch.setitem(pipeline.REGISTRATIONS, "cascade_ecc", lambda *a: (None, {"status": "failed"}))
    out = tmp_path / "failed"
    report = pipeline.run(ref, ref, out)
    assert report["registration_failed"] and report["changed_pixels"] == 0
    assert not (out / "aligned.png").exists()
    assert json.loads((out / "boxes.json").read_text())["merged_boxes"] == []
    assert not np.load(out / "score.npy").any()
    assert json.loads((out / "outlines.json").read_text())["regions"] == []


def test_registration_cache_preserves_measured_time(monkeypatch):
    from changedet import evaluate as module
    calls = []
    def registration(a, b):
        calls.append(1)
        return np.eye(3), {"status": "ok"}
    monkeypatch.setitem(module.BUILTIN_REGISTER, "counted", registration)
    ref = np.full((40, 60, 3), 70, np.uint8)
    gt = np.zeros(ref.shape[:2], bool)
    sample = Sample("pair", "test", ref, ref, H_gt=np.eye(3), mask_gt=gt, valid=np.ones_like(gt))
    cache = {}
    rows1, _, _ = evaluate([sample], register="counted", change="absdiff", registration_cache=cache, verbose=False)
    rows2, _, _ = evaluate([sample], register="counted", change="ssim", registration_cache=cache, verbose=False)
    assert len(calls) == 1
    assert rows1[0]["reg_time_s"] == rows2[0]["reg_time_s"]
    assert rows1[0]["fp"] == rows2[0]["fp"] == 0


def test_constant_float32_score_threshold_excludes_equal_values():
    for value in [0.0, 0.1, 1.0]:
        score = np.full((5, 6), value, np.float32)
        assert not (score >= otsu_threshold(score)).any()
