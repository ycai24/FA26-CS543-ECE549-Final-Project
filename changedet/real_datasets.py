"""Manifest-based labeled pairs and explicit VL-CMU-CD palette semantics.

pairs.csv columns: ref,tgt,mask,split,encoding[,valid]. All paths are relative
and must stay under the dataset root. The mask is on the reference grid.
encoding=binary: 0 background, 1 or 255 change.
encoding=vlcmu_palette: black ignored, white unchanged, documented colors change.
No homography is invented for real pairs without geometric ground truth.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

PALETTE = np.array([[136, 0, 21], [237, 28, 36], [255, 127, 39], [255, 242, 0],
                    [34, 177, 76], [0, 162, 232], [63, 72, 204], [163, 73, 164],
                    [255, 174, 201], [181, 230, 29]], dtype=np.uint8)


def decode_mask(path, encoding):
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    if encoding == "binary":
        if not np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) or not np.array_equal(rgb[:, :, 0], rgb[:, :, 2]):
            raise ValueError("binary masks must be grayscale; use vlcmu_palette for color labels")
        gray = rgb[:, :, 0]
        return gray > (0 if gray.max() <= 1 else 127), np.ones(gray.shape, bool)
    if encoding != "vlcmu_palette":
        raise ValueError(f"unknown mask encoding {encoding!r}")
    ignore = (rgb == 0).all(axis=2)
    unchanged = (rgb == 255).all(axis=2)
    change = np.zeros(ignore.shape, bool)
    for color in PALETTE:
        change |= (rgb == color).all(axis=2)
    if not (ignore | unchanged | change).all():
        raise ValueError("unrecognized VL-CMU palette colors; use original lossless label images")
    return change, ~ignore


class PairDataset:
    def __init__(self, root, sets=None, limit=None):
        self.root = Path(root).resolve()
        manifest = self.root / "pairs.csv"
        with manifest.open(newline="") as file:
            rows = list(csv.DictReader(file))
        required = {"ref", "tgt", "mask", "split", "encoding"}
        if not rows or not required <= rows[0].keys():
            raise ValueError(f"{manifest} needs columns {sorted(required)} and at least one row")
        self.rows = [r for r in rows if sets is None or r["split"] in sets]
        if limit is not None:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError("no real-image pairs match the requested split")
        self.ids = [r["ref"] + "|" + r["tgt"] for r in self.rows]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate image pairs in manifest")

    def _path(self, relative):
        p = (self.root / relative).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("dataset paths must remain inside its root")
        return p

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        # Deferred imports avoid a datasets <-> real_datasets import cycle.
        from .datasets import Sample, load_mask, load_rgb
        for i, row in enumerate(self.rows):
            ref, tgt = load_rgb(self._path(row["ref"])), load_rgb(self._path(row["tgt"]))
            mask, valid = decode_mask(self._path(row["mask"]), row["encoding"])
            if mask.shape != ref.shape[:2]:
                raise ValueError("ground-truth mask must match the reference grid; labels are never resized")
            if row.get("valid"):
                extra = load_mask(self._path(row["valid"]))
                if extra.shape != valid.shape:
                    raise ValueError("valid mask shape differs from reference")
                valid &= extra
            yield Sample(str(i), row["split"], ref, tgt, mask_gt=mask, valid=valid,
                         meta={"ref": row["ref"], "tgt": row["tgt"], "encoding": row["encoding"]})


def valid_without_black_padding(image):
    """Exclude exact-black components touching the image boundary.

    Dataset-specific support heuristic for already-warped real pairs, not a
    general shadow detector. Interior black regions remain valid. Prefer an
    explicit acquisition-validity mask when the dataset provides one.
    """
    black = (image == 0).all(axis=2).astype(np.uint8)
    _, labels = cv2.connectedComponents(black, connectivity=8)
    boundary = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    boundary = boundary[boundary != 0]
    return ~np.isin(labels, boundary)
