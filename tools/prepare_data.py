"""Download public benchmarks and create an explicit labeled-pair manifest.

Examples:
    python tools/prepare_data.py hpatches --root data
    python tools/prepare_data.py vlcmu --root data
    python tools/prepare_data.py manifest --root data/VL-CMU-CD-binary255

VL-CMU uses a binary-label research mirror because the older linked Drive file
was unavailable. The source, revision, hashes and discovered split counts are
recorded; do not describe the mirror as a verified original release protocol.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URLS = {
    "hpatches": "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip",
    "vlcmu": "https://huggingface.co/datasets/Flourish/VL-CMU-CD/resolve/fafe253ee82723e352d146379f7613da4fd7133b/VL-CMU-CD-binary255.zip",
}


def extract(archive, root):
    root = root.resolve()
    with ZipFile(archive) as z:
        for item in z.infolist():
            dest = (root / item.filename).resolve()
            if not dest.is_relative_to(root):
                raise ValueError("archive contains a path outside the destination")
        z.extractall(root)


def manifest(root):
    """Pair same relative stems under each split's t0/t1/mask directories."""
    rows = []
    for split in ["train", "test"]:
        base = root / split
        # The actual directory names of the published mirror are checked here.
        candidates = [(base / a, base / b, base / c) for a, b, c in [
            ("t0", "t1", "mask"), ("A", "B", "label"),
            ("Image_T0", "Image_T1", "Ground Truth"),
        ]]
        found = next((triple for triple in candidates if all(p.is_dir() for p in triple)), None)
        if found is None:
            raise ValueError(f"No supported image/mask folders under {base}; use a manually verified pairs.csv")
        refdir, tgtdir, maskdir = found
        def index(folder):
            result = {}
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]:
                    key = path.relative_to(folder).with_suffix("").as_posix()
                    if key in result:
                        raise ValueError("ambiguous duplicate image stem")
                    result[key] = path
            return result
        refs, targets, masks = map(index, found)
        if refs.keys() != targets.keys() or refs.keys() != masks.keys():
            raise ValueError("Reference, target, and mask names do not pair exactly")
        valid_folder = root / "valid" / split
        valid_folder.mkdir(parents=True, exist_ok=True)
        from changedet.datasets import load_rgb
        from changedet.real_datasets import valid_without_black_padding
        import cv2
        import numpy as np
        for key, ref in refs.items():
            reference, target = load_rgb(ref), load_rgb(targets[key])
            if reference.shape != target.shape:
                raise ValueError("The binary mirror expects prealigned equal-sized pairs")
            valid = valid_without_black_padding(reference) & valid_without_black_padding(target)
            valid_path = valid_folder / (key + ".png")
            valid_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(valid_path), valid.astype(np.uint8) * 255)
            rows.append(dict(ref=ref.relative_to(root).as_posix(), tgt=targets[key].relative_to(root).as_posix(),
                             mask=masks[key].relative_to(root).as_posix(), split=split, encoding="binary", valid=valid_path.relative_to(root).as_posix()))
    with (root / "pairs.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=["ref", "tgt", "mask", "split", "encoding", "valid"])
        w.writeheader()
        w.writerows(rows)
    return {split: sum(row["split"] == split for row in rows) for split in ["train", "test"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=[*URLS, "manifest"])
    p.add_argument("--root", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.kind == "manifest":
        print(json.dumps(manifest(args.root), indent=2))
        return
    url = URLS[args.kind]
    folder = args.root / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / url.rsplit("/", 1)[-1]
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix + ".partial")
        with urlopen(url, timeout=60) as source, partial.open("wb") as dest:
            while block := source.read(8 * 1024 * 1024):
                dest.write(block)
        partial.rename(archive)
    extract(archive, args.root)
    hasher = hashlib.sha256()
    with archive.open("rb") as file:
        while block := file.read(8 * 1024 * 1024):
            hasher.update(block)
    digest = hasher.hexdigest()
    (folder / (archive.name + ".source.json")).write_text(json.dumps(dict(url=url, sha256=digest), indent=2))
    print("Extracted", archive, "to", args.root)


if __name__ == "__main__":
    main()
