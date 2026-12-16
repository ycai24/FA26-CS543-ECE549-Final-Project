import csv

import cv2
import numpy as np
import pytest

from changedet.datasets import open_dataset
from changedet.real_datasets import decode_mask


def test_vlcmu_palette_does_not_count_white_or_black_as_change(tmp_path):
    # RGB: ignored black, unchanged white, vehicle, bin.
    rgb = np.array([[[0, 0, 0], [255, 255, 255], [181, 230, 29], [237, 28, 36]]], np.uint8)
    path = tmp_path / "mask.png"
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    change, valid = decode_mask(path, "vlcmu_palette")
    assert change.tolist() == [[False, False, True, True]]
    assert valid.tolist() == [[False, True, True, True]]
    with pytest.raises(ValueError, match="binary"):
        decode_mask(path, "binary")


@pytest.mark.parametrize("positive", [1, 255])
def test_binary_manifest_without_inventing_homography(tmp_path, positive):
    image = np.full((30, 40, 3), 100, np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[5:10, 7:12] = positive
    for name in ["ref.png", "tgt.png"]:
        cv2.imwrite(str(tmp_path / name), image)
    cv2.imwrite(str(tmp_path / "mask.png"), mask)
    with (tmp_path / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ref", "tgt", "mask", "split", "encoding"])
        writer.writeheader()
        writer.writerow(dict(ref="ref.png", tgt="tgt.png", mask="mask.png", split="test", encoding="binary"))
    ds = open_dataset("pairs", tmp_path, ["test"])
    sample = next(iter(ds))
    assert sample.H_gt is None and sample.mask_gt.sum() == 25
    assert sample.valid.all()


def test_padding_exclusion_keeps_interior_black_and_dark_pixels():
    from changedet.real_datasets import valid_without_black_padding
    image = np.full((20, 30, 3), 100, np.uint8)
    image[:, :3] = 0
    image[7:10, 10:15] = 0
    image[12:15, :2] = 1  # Very dark but not exact missing-data black.
    valid = valid_without_black_padding(image)
    assert not valid[0, 0]
    assert valid[8, 12]
    assert valid[13, 1]
