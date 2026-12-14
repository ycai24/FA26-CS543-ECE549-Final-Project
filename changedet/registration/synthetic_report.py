"""Summarize Step 7 by split, degradation and level, including repeated controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..metrics import registration_summary
from ._methods import METHODS
from .synthetic import SPLITS
from .tune import save_csv

LABELS = {"sift": "SIFT", "orb": "ORB baseline", "orb_tuned": "ORB tuned"}
FACTORS = {
    "viewpoint": "Viewpoint (corner offset, px)",
    "noise": "Noise (intensity SD)",
    "blur": "Blur (SD, px)",
    "illum": "Illumination (strength)",
    "shadow": "Shadow (light removed)",
    "occlusion": "Occlusion (area fraction)",
}


def summarize(rows):
    errors = [float(r["corner_err"]) for r in rows]
    stats = registration_summary(errors, [float(r["reg_time_s"]) for r in rows])
    return dict(
        **stats,
        passed5=sum(e <= 5 for e in errors),
        median_grid_px=float(np.median([float(r["grid_px"]) for r in rows])),
    )


def deduplicate(rows):
    """Use the first occurrence per method for the image-pair weighted summary."""
    unique = {}
    for r in rows:
        key = (r["digest"], r["method"])
        if key in unique and r["corner_err"] != unique[key]["corner_err"]:
            raise ValueError("Inconsistent repeated control")
        unique.setdefault(key, r)
    return list(unique.values())


def tables(data, out):
    metrics = out / "metrics"
    config = json.loads((metrics / "config.json").read_text())
    with (metrics / "per_pair.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (split, cond, f"{i:04d}", m)
        for split, manifest in config["manifests"].items()
        for cond in manifest["sets"]
        for i in range(manifest["n_pairs"])
        for m in METHODS
    }
    if (
        len(rows) != len(expected)
        or {(r["split"], r["condition"], r["pid"], r["method"]) for r in rows}
        != expected
    ):
        raise ValueError("Incomplete or duplicated registration records")
    hashes = {}
    for r in rows:
        path = data / r["split"] / r["condition"] / r["pid"]
        if path not in hashes:
            digest = hashlib.sha256()
            for filename in ("ref.png", "tgt.png", "H_gt.npy"):
                digest.update((path / filename).read_bytes())
            hashes[path] = digest.hexdigest()
        r["digest"] = hashes[path]
    summary, levels = [], []
    for split in (*SPLITS, "pooled"):
        for method in METHODS:
            batch = [
                r
                for r in rows
                if r["method"] == method and split in ("pooled", r["split"])
            ]
            for group in ("all", "unique", *FACTORS, "mixed"):
                subset = (
                    deduplicate(batch)
                    if group == "unique"
                    else [r for r in batch if group in ("all", r["factor"])]
                )
                summary.append(
                    dict(split=split, method=method, group=group, **summarize(subset))
                )
            for cond in sorted({r["condition"] for r in batch}):
                subset = [r for r in batch if r["condition"] == cond]
                levels.append(
                    dict(
                        split=split,
                        method=method,
                        condition=cond,
                        factor=subset[0]["factor"],
                        level=subset[0]["level"],
                        **summarize(subset),
                    )
                )
    save_csv(metrics / "summary.csv", summary)
    save_csv(metrics / "levels.csv", levels)
    return rows, summary, levels


def plot(out, summary, levels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = out / "plots"
    dest.mkdir(exist_ok=True)
    colors = ["#007774", "#83758f", "#dc6022"]
    for split in ("pooled", "validation", "tune"):
        fig, axes = plt.subplots(
            2, 3, figsize=(14, 7), layout="constrained", sharey=True
        )
        for ax, (factor, title) in zip(axes.flat, FACTORS.items()):
            for (method, label), color, marker in zip(
                LABELS.items(), colors, ["o", "s", "^"]
            ):
                subset = sorted(
                    [
                        r
                        for r in levels
                        if r["factor"] == factor
                        and r["method"] == method
                        and r["split"] == split
                    ],
                    key=lambda r: float(r["level"]),
                )
                x = [float(r["level"]) for r in subset]
                ax.plot(
                    x,
                    [100 * r["success@5px"] for r in subset],
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=2,
                    markersize=6,
                )
            ax.set(xticks=x, ylim=(-4, 105), title=title)
            ax.grid(axis="y", alpha=0.23)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(loc="lower left")
        fig.suptitle(
            f"Synthetic benchmark    /    {split.title()}    /    {subset[0]['n']} pairs per level",
            fontsize=17,
        )
        fig.supylabel("Corner error within 5 px (%)")
        fig.savefig(dest / f"{split}.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    groups = [*FACTORS, "mixed"]
    for ax, key, mult, title in zip(
        axes,
        ["success@5px", "median_corner_err", "mean_time_s"],
        [100, 1, 1000],
        [
            "Success within 5 px (%)",
            "Median corner error (px)",
            "Mean registration time (ms)",
        ],
    ):
        for i, ((m, label), color) in enumerate(zip(LABELS.items(), colors)):
            values = {
                r["group"]: r[key] * mult
                for r in summary
                if r["method"] == m and r["split"] == "pooled"
            }
            ax.barh(
                np.arange(7) + (i - 1) * 0.25,
                [values[g] for g in groups],
                height=0.24,
                label=label,
                color=color,
            )
        ax.set_yticks(range(7), [g.title() for g in groups])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Synthetic benchmark    /    Per-factor results across both splits", fontsize=17
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(dest / "summary.png", dpi=140)
    plt.close(fig)


def package(out, rows):
    pairs = {}
    for r in rows:
        path = r["comparison"]
        if not (out / path).is_file():
            raise FileNotFoundError(path)
        pair = pairs.setdefault(
            path,
            dict(
                path=path,
                split=r["split"],
                factor=r["factor"],
                name=f"{r['condition']} / {r['source']} / {r['split']}",
            ),
        )
        e = float(r["corner_err"])
        pair[r["method"]] = round(e, 3) if np.isfinite(e) else None
    page = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Step 7 | Synthetic Benchmark</title>
<style>body{font:16px system-ui;color:#ebf2f5;background:#122430;width:94%;margin:2% auto}
a,#info{color:#8de4d6}select,button{font:inherit;padding:6px;margin:3px;color:white;background:#204151;border:1px solid #68818e;border-radius:6px;max-width:85vw}img{width:100%}</style>
<h2>Step 7 ・ 合成影像對齊</h2>
<p><a href="plots/summary.png">各因素比較</a>　<a href="plots/pooled.png">強度變化</a>　<a href="plots/validation.png">驗證組</a>　<a href="metrics/summary.csv">統計表</a></p>
<select id="split"><option value="">全部資料</option><option>validation</option><option>tune</option></select>
<select id="factor"><option value="">所有因素</option></select>
<select id="sort"><option value="">依測試條件</option><option value="sift">SIFT 誤差大到小</option><option value="orb">ORB 原始誤差大到小</option><option value="orb_tuned">ORB 調參誤差大到小</option></select>
<br><button id="prev">←</button><select id="choice"></select><button id="next">→</button>
<p id="info"></p><a id="zoom"><img id="pic" alt="影像對齊比較"></a>
<p>上至下為 SIFT、原始 ORB、調參 ORB。灰色表示未重疊。點圖查看原尺寸。</p>
<script>
const pairs=DATA,el=id=>document.getElementById(id);
let list=[];
for(const g of new Set(pairs.map(r=>r.factor)))el('factor').add(new Option(g,g));
function show(){let i=el('choice').selectedIndex,r=list[i];
el('info').textContent=(i+1)+' / '+list.length+'　四角誤差 (px)　SIFT '+(r.sift??'失敗')+'　ORB '+(r.orb??'失敗')+'　ORB tuned '+(r.orb_tuned??'失敗');
el('pic').src=el('zoom').href=r.path}
function refresh(){let k=el('sort').value;
list=pairs.filter(r=>['split','factor'].every(f=>!el(f).value||r[f]===el(f).value));
list.sort((a,b)=>k?(b[k]??Infinity)-(a[k]??Infinity):a.name.localeCompare(b.name,'en',{numeric:true}));
el('choice').replaceChildren(...list.map(r=>new Option(r.name)));show()}
function move(n){el('choice').selectedIndex=(el('choice').selectedIndex+n+list.length)%list.length;show()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('choice').onchange=show;el('split').onchange=el('factor').onchange=el('sort').onchange=refresh;refresh()
</script></html>"""
    payload = json.dumps(list(pairs.values()), allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("DATA", payload), encoding="utf-8")
    with ZipFile(out / "step7.zip", "w") as z:
        for p in [
            out / "index.html",
            *(out / "plots").glob("*.png"),
            *(out / "metrics").glob("*"),
            *(out / path for path in pairs),
        ]:
            z.write(p, p.relative_to(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/synth"))
    parser.add_argument("--out", type=Path, default=Path("results/synthetic"))
    args = parser.parse_args()
    records, summary, levels = tables(args.data, args.out)
    plot(args.out, summary, levels)
    package(args.out, records)
