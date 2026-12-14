"""Registration checks using generated arrays and a bundled sample image."""

import json
from collections import Counter

import cv2
import numpy as np
import pytest
from skimage.data import astronaut

from changedet.datasets import Sample
from changedet.geometry import corner_error, warp_to_ref
from changedet.registration.compare import grid_error, render_row
from changedet.registration.lighting import CASTS, EVS, lighting, schedule
from changedet.registration.orb import register as orb
from changedet.registration.sift import register as sift
from changedet.registration.visualize import draw_comparison_row, run_pair


@pytest.fixture(params=[sift, orb], ids=["sift", "orb"])
def register(request):
    """Run each baseline against the same input and accuracy criteria."""
    cv2.setRNGSeed(0)
    return request.param


# Geometry: estimated homographies map target pixels to reference pixels.
def test_known_projective_transform(register):
    rng = np.random.default_rng(12)
    ref = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    ref = cv2.GaussianBlur(ref, (3, 3), 0.6)
    H_gt = np.array([[1.01, -0.035, 16], [0.025, 0.99, -9], [0.00004, -0.00003, 1.0]])
    # Larger target also verifies that equal input dimensions are not required.
    tgt = cv2.warpPerspective(ref, np.linalg.inv(H_gt), (500, 380))
    H, info = register(ref, tgt)
    assert H is not None, info
    assert corner_error(H, H_gt, 500, 380) < 2.0
    assert info["inliers"] >= 4
    aligned, valid = warp_to_ref(tgt, H, ref.shape)
    assert valid.mean() > 0.8
    assert np.abs(aligned.astype(float) - ref)[valid].mean() < 25


@pytest.mark.parametrize("angle,scale", [(30, 1.0), (-30, 0.85), (60, 1.1)])
def test_rotation_and_scale(register, angle, scale):
    """Recover substantial in-plane rotation, with optional scale change."""

    ref = cv2.resize(astronaut(), (480, 480))
    ref_to_tgt = np.eye(3)
    ref_to_tgt[:2] = cv2.getRotationMatrix2D((239.5, 239.5), angle, scale)
    tgt = cv2.warpPerspective(ref, ref_to_tgt, (480, 480))
    H, info = register(ref, tgt)
    assert H is not None, info
    # Use the benchmark's 5 px success level for this rotation/scale smoke test.
    assert corner_error(H, np.linalg.inv(ref_to_tgt), 480, 480) < 5.0


@pytest.fixture
def blank_pair():
    image = np.zeros((120, 320, 3), dtype=np.uint8)
    return Sample("pair", "viewpoint", image, image, H_gt=np.eye(3))


def test_grid_projection_error(blank_pair):
    # A 3 by 4 pixel translation gives a 5 pixel Euclidean error everywhere.
    shifted = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]])
    assert grid_error(shifted, blank_pair) == pytest.approx(5)
    assert grid_error(blank_pair.H_gt, blank_pair) == 0
    assert np.isinf(grid_error(None, blank_pair))


# Input validation and expected registration failures.
def test_textureless_images_fail_cleanly(register):
    image = np.zeros((160, 200, 3), dtype=np.uint8)
    H, info = register(image, image)
    assert H is None
    assert info["status"] == "insufficient_features"


def test_invalid_image_is_rejected(register):
    # OpenCV's implicit conversions must not hide an incorrect public input type.
    image = np.zeros((100, 100, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="RGB uint8"):
        register(image, image)


@pytest.mark.parametrize(
    "options", [{"ratio": 0}, {"ratio": 1}, {"ransac_px": 0}, {"ransac_px": np.nan}]
)
def test_invalid_parameters(register, blank_pair, options):
    """Reject invalid settings before attempting to extract features."""
    with pytest.raises(ValueError, match="ratio|ransac_px"):
        register(blank_pair.ref, blank_pair.tgt, **options)


# Single-pair and batch output, including invalid coverage.
def test_visualization_outputs_and_shared_region(tmp_path):

    ref = cv2.resize(astronaut(), (320, 320))
    H_gt = np.array([[1.0, 0.0, 14.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]])
    tgt = cv2.warpPerspective(ref, np.linalg.inv(H_gt), (320, 320))
    # Exclude a small region so the shared scoring mask can be checked directly.
    mask = np.ones(ref.shape[:2], dtype=bool)
    mask[100:140, 100:140] = False
    report = run_pair(ref, tgt, tmp_path, H_gt=H_gt, score_mask=mask)
    assert report["status"] == "ok"
    assert report["corner_error_px"] < 1
    assert report["mae_after"] < report["mae_before"]
    for filename in (
        "aligned.png",
        "overlay.png",
        "comparison.png",
        "valid.png",
        "difference_before.png",
        "difference_after.png",
        "H.npy",
    ):
        assert (tmp_path / filename).is_file()
    valid = cv2.imread(str(tmp_path / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    region = valid & mask
    assert region.any() and report["scored_pixels"] == region.sum()
    aligned = cv2.cvtColor(cv2.imread(str(tmp_path / "aligned.png")), cv2.COLOR_BGR2RGB)
    for key, image in [("mae_before", tgt), ("mae_after", aligned)]:
        expected = np.abs(ref[region].astype(float) - image[region]).mean()
        assert report[key] == pytest.approx(expected)
    assert json.loads((tmp_path / "report.json").read_text()) == report


def test_failed_pair_comparison_is_explicit(tmp_path):
    """Failure must still show the inputs, without inventing an aligned result."""

    blank = np.zeros((100, 120, 3), dtype=np.uint8)
    report = run_pair(blank, blank, tmp_path)
    assert report["status"] == "insufficient_features"
    assert (tmp_path / "comparison.png").exists()
    assert (tmp_path / "ref.png").exists()
    assert not (tmp_path / "aligned.png").exists()
    assert json.loads((tmp_path / "report.json").read_text())["status"] != "ok"


def test_four_panel_comparison_masks_unobserved_pixels():
    """Only the difference on target-covered pixels should be displayed."""
    import matplotlib.pyplot as plt

    ref = np.full((20, 30, 3), 100, np.uint8)
    aligned = ref.copy()
    aligned[:, :5] = 0
    valid = np.ones((20, 30), bool)
    valid[:, :5] = False
    fig, axes = plt.subplots(1, 4)
    draw_comparison_row(axes, ref, ref, aligned, valid, "SIFT")
    assert len(fig.axes) == 4
    shown = axes[3].images[0].get_array()
    assert np.all(shown.mask[:, :5])
    assert np.all(shown[:, 5:] == 0)
    assert axes[3].images[0].get_clim() == (0, 255)
    plt.close(fig)


def test_batch_comparison_marks_missing_coverage(blank_pair):
    shifted = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]])
    row = render_row(blank_pair, shifted, "sift", 5)
    assert row.shape == (168, 1280, 3)
    assert (row[100, 640] == 180).all()
    assert (row[100, 960] == 180).all()
    assert (row[100, 800] == 0).all()
    failed = render_row(blank_pair, None, "orb", float("inf"))
    assert (failed[-1, 800] == 180).all()


# Lighting transforms and experiment reproducibility.
def test_lighting_controls_and_luma():

    rgb = np.random.default_rng(21).integers(0, 256, (80, 90, 3), dtype=np.uint8)
    assert np.array_equal(lighting(rgb), rgb)
    assert np.all(lighting(rgb, -1) <= rgb)
    assert np.all(lighting(rgb, 1) >= rgb)
    for ev in (-2, 0, 2):
        neutral = cv2.cvtColor(lighting(rgb, ev), cv2.COLOR_RGB2GRAY)
        for cast in CASTS:
            shifted = lighting(rgb, ev, cast)
            gray = cv2.cvtColor(shifted, cv2.COLOR_RGB2GRAY)
            assert abs(gray.mean() - neutral.mean()) < 0.55
    sample = np.full((4, 4, 3), 120, dtype=np.uint8)
    warm = lighting(sample, cast="warm2")[0, 0]
    cool = lighting(sample, cast="cool2")[0, 0]
    assert warm[0] > warm[1] > warm[2]
    assert cool[0] < cool[1] < cool[2]


def test_experiment_schedule():

    for i in range(25):
        cases = list(schedule(i))
        assert cases == list(schedule(i))
        assert len(set(cases)) == 48
        assert Counter(g for g, *_ in cases) == {"C": 4, "VI": 20, "VC": 20, "VIC": 4}
        joint = [case for case in cases if case[0] == "VIC"]
        assert {v for _, _, v, _ in joint} == set(EVS)
        assert {c for _, _, _, c in joint} == set(CASTS)


# Parameter search must reproduce the public registration path at the defaults.
def test_search_matches_public_baselines(monkeypatch):
    from dataclasses import replace

    from changedet.registration import tune

    image = np.random.default_rng(31).integers(0, 256, (180, 240, 3), dtype=np.uint8)
    truth = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    target = cv2.warpPerspective(image, np.linalg.inv(truth), (240, 180))
    sample = Sample("sample", "V", image, target, H_gt=truth)
    monkeypatch.setattr(tune, "sample_for", lambda root, r: sample)
    monkeypatch.setattr(tune, "RATIOS", (0.75,))
    monkeypatch.setattr(tune, "THRESHOLDS", (3,))
    monkeypatch.setattr(tune, "FEATURES", {"sift": (0,), "orb": (3000,)})
    threads = cv2.getNumThreads()
    try:
        scores = tune.search_pair((None, None))
        for method, register in (("sift", sift), ("orb", orb)):
            H, _ = register(image, target)
            assert H is not None
            expected = corner_error(H, truth, 240, 180)
            key = (method, tune.BASE[method]["nfeatures"], 0.75, 3)
            assert scores[key] == pytest.approx(expected)
        blank = np.zeros_like(image)
        sample = replace(sample, ref=blank, tgt=blank)
        assert all(np.isinf(v) for v in tune.search_pair((None, None)).values())
    finally:
        cv2.setNumThreads(threads)


def test_tuning_prioritizes_success_over_median():
    from changedet.registration.tune import rank

    a = {
        "success@5px": 0.90,
        "success@3px": 0.75,
        "median_corner_err": 1.0,
        "nfeatures": 3000,
    }
    assert rank(a) < rank({**a, "success@5px": 0.89, "median_corner_err": 0.2})
    assert rank(a) < rank({**a, "success@3px": 0.74, "median_corner_err": 0.2})
    assert rank(a) < rank({**a, "median_corner_err": 1.2})


def test_tuned_orb_entry_point(monkeypatch):
    from changedet.evaluate import resolve
    from changedet.registration import orb as module

    def capture(ref, tgt, **params):
        return None, params

    monkeypatch.setattr(module, "register", capture)
    entry = resolve("changedet.registration.orb:register_tuned", {})
    _, params = entry(None, None)
    assert params.pop("method") == "orb_tuned_ransac"
    assert params == {"ratio": 0.70, "ransac_px": 5.0, "nfeatures": 5000}


def test_synthetic_summary_counts_failures_and_repeated_controls():
    from changedet.registration.synthetic_report import deduplicate, summarize

    row = dict(
        method="orb", digest="scene1", corner_err="5", reg_time_s="0.1", grid_px="1"
    )
    failed = dict(row, digest="scene2", corner_err="inf", grid_px="inf")
    raw = [row, row.copy(), failed]
    assert summarize(raw)["success@5px"] == pytest.approx(2 / 3)
    stats = summarize(deduplicate(raw))
    assert stats["n"] == 2
    assert stats["failures"] == 1
    assert stats["success@5px"] == 0.5
    assert len(deduplicate([row, dict(row, method="sift")])) == 2
    with pytest.raises(ValueError, match="Inconsistent"):
        deduplicate([row, dict(row, corner_err="2")])


def test_hpatches_preview_keeps_native_geometry_for_unequal_sizes():
    from changedet.registration.hpatches_report import HEADER, HEIGHT, W, panel

    ref = np.full((100, 200, 3), 80, np.uint8)
    tgt = np.full((150, 120, 3), 80, np.uint8)
    original = tgt.copy()
    row = panel(ref, tgt, "orb_tuned", np.eye(3), 0.0, 0.0)
    assert row.shape == (HEIGHT + HEADER, 4 * W, 3)
    # Native-size images remain centered. The right edge of ref lacks target data.
    y = HEADER + HEIGHT // 2
    for column in (2, 3):
        assert np.all(row[y, column * W + W // 2 + 60] == 180)
    assert np.all(row[y, 2 * W + W // 2] == 80)
    assert np.array_equal(original, tgt)
    failed = panel(ref, tgt, "sift", None, float("inf"), float("inf"))
    assert np.array_equal(row[HEADER:, : 2 * W], failed[HEADER:, : 2 * W])


def test_hpatches_failures_count_against_success(tmp_path):
    from changedet.registration.hpatches_report import METHODS, tables

    (tmp_path / "metrics").mkdir()
    rows = [
        dict(
            method=method,
            group=group,
            scene=group + "_example",
            reg_failed=error == float("inf"),
            reg_time_s=0.01,
            corner_err=error,
            grid_px=error,
        )
        for method in METHODS
        for group in ("v", "i")
        for error in (1.0, 3.0, 5.0, 8.0, float("inf"))
    ]
    summary = tables(rows, tmp_path)
    assert len(summary) == 9
    for row in summary:
        assert row["success@5px"] == pytest.approx(0.6)
        assert row["no_model"] == (2 if row["group"] == "all" else 1)
        assert row["median_corner_err"] == 5
        assert row["grid_success@5px"] == pytest.approx(0.6)


def test_hpatches_grid_and_corner_decisions_are_independent():
    from changedet.registration.hpatches_report import score_summary

    rows = [dict(reg_failed=False, reg_time_s=0.1, corner_err=9000.0, grid_px=5.0)]
    stats = score_summary(rows)
    assert stats["success@5px"] == 0
    assert stats["grid_success@5px"] == 1
    assert stats["grid_success@3px"] == 0


def test_paired_orb_changes():
    """Net gain must account for regressions and include exactly five pixels."""
    from changedet.registration.final_analysis import paired

    trials = [
        dict(pid=i, method=method, corner_err=error)
        for i, errors in enumerate([(1, 6, 5), (1, 5, np.inf), (1, 7, 4)])
        for method, error in zip(("sift", "orb", "orb_tuned"), errors)
    ]
    result = paired("sample", trials, 3)
    assert (result["gained"], result["lost"], result["net"]) == (2, 1, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        paired("sample", trials[:-1], 3)
    with pytest.raises(ValueError, match="Repeated"):
        paired("sample", trials + trials[:1], 3)


def test_registration_miss_categories():
    """Distinguish missing estimates from high corner error on a visible overlap."""
    from changedet.registration.final_analysis import stats

    trials = [
        dict(method="orb", corner_err=e, grid_px=g, status=s, reg_time_s=0.1)
        for e, g, s in [
            (5, 1, "ok"),
            (8, 2, "ok"),
            (np.inf, np.inf, "homography_failed"),
        ]
    ]
    row = next(stats("sample", trials))
    assert row["passed5"] == row["no_model"] == row["over5_with_model"] == 1
    assert row["over5_but_grid_le5"] == 1


@pytest.mark.parametrize(
    "entry, label",
    [
        ("sift:register", "sift_ransac"),
        ("orb:register", "orb_ransac"),
        ("orb:register_tuned", "orb_tuned_ransac"),
    ],
)
def test_evaluator_registration_contract(entry, label, blank_pair):
    """A degenerate target should be scored as a failure without stopping a run."""
    from changedet.evaluate import evaluate

    ref = blank_pair.ref
    sample = Sample("line", "test", ref, ref[:1], H_gt=np.eye(3))
    rows, _, _ = evaluate(
        [sample], register=f"changedet.registration.{entry}", verbose=False
    )
    assert rows[0]["reg_failed"]
    assert rows[0]["reg_status"] == "insufficient_features"
    assert rows[0]["reg_method"] == label
    assert np.isinf(rows[0]["corner_err"])


def test_visible_grid_success_includes_failures_and_boundary():
    """Grid and corner decisions can disagree in either direction."""
    from changedet.registration.final_analysis import stats

    rows = [
        dict(method="sift", corner_err=c, grid_px=g, status=status, reg_time_s=0.1)
        for c, g, status in [
            (8, 5, "ok"),
            (2, 5.01, "ok"),
            (6, 1, "ok"),
            (np.inf, np.inf, "homography_failed"),
        ]
    ]
    result = next(stats("sample", rows))
    assert result["grid_passed5"] == 2
    assert result["grid_success_5px"] == 0.5
    assert result["over5_but_grid_le5"] == 2
    assert result["corner_only"] == 1
    assert result["grid_minus_corner_pp"] == 25


def test_grid_uses_ground_truth_visibility(blank_pair):
    """Points beyond the true reference boundary must not dilute the score."""
    blank_pair.H_gt = np.array([[1.0, 0.0, 200.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    estimate = blank_pair.H_gt.copy()
    estimate[0, 0] = 1.1
    x = np.linspace(0, 319, 21)
    assert grid_error(estimate, blank_pair) == pytest.approx(
        0.1 * x[x + 200 < 320].mean()
    )
