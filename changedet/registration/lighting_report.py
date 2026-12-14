"""Combine the Step 5 controls and lighting runs, and plot matched conditions."""

import argparse
import csv
import json
from zipfile import ZipFile
from collections import Counter
from pathlib import Path

import numpy as np

from ..metrics import registration_summary
from .lighting import METHODS

COUNTS = {"V": 125, "I": 125, "C": 100, "VI": 500, "VC": 500, "VIC": 100}


def read_rows(out):
    with (out / "metrics/raw/lighting/per_pair.csv").open() as f:
        rows = list(csv.DictReader(f))
    for method in METHODS:
        with (out / "metrics/raw" / method / "per_pair.csv").open() as f:
            for r in csv.DictReader(f):
                k = int(r["target"])
                view = r["group"] == "viewpoint"
                rows.append(
                    dict(
                        pid=r["pid"],
                        scene=r["pid"].rsplit("_", 2)[0],
                        split=r["split"],
                        group="V" if view else "I",
                        target=k,
                        yaw_abs=5 * (k - 1) if view else 0,
                        ev=0 if view else [-1, 1, -2, 2, -3][k - 2],
                        cast="neutral",
                        method=method,
                        inliers=r["reg_inliers"],
                        matches=r["reg_matches"],
                        status=r["reg_status"],
                        **{
                            key: r[key]
                            for key in (
                                "corner_err",
                                "gt_grid_error_px",
                                "reg_time_s",
                                "reg_failed",
                            )
                        },
                    )
                )
    for r in rows:
        for key in ("corner_err", "gt_grid_error_px", "reg_time_s"):
            r[key] = float(r[key])
        for key in ("ev", "yaw_abs", "target"):
            r[key] = int(r[key])
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        if Counter(r["group"] for r in subset) != COUNTS or len(
            {r["pid"] for r in subset}
        ) != sum(COUNTS.values()):
            raise ValueError(f"Incomplete or duplicate {method} results")
    return rows


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    stats = registration_summary(
        [r["corner_err"] for r in rows], [r["reg_time_s"] for r in rows]
    )
    stats["median_grid_px"] = float(np.median([r["gt_grid_error_px"] for r in rows]))
    stats["passed_5px"] = sum(r["corner_err"] <= 5 for r in rows)
    return stats


def heatmaps(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    cells = []
    for method in METHODS:
        for group, axis, levels in [
            ("VI", "ev", [-2, -1, 0, 1, 2]),
            ("VC", "cast", ["warm2", "warm1", "neutral", "cool1", "cool2"]),
        ]:
            for yaw in range(5, 26, 5):
                for level in levels:
                    # Reuse exactly the original V pairs for the centre column.
                    batch = [
                        r
                        for r in rows
                        if r["method"] == method
                        and r["group"] in (group, "V")
                        and r["yaw_abs"] == yaw
                        and r[axis] == level
                    ]
                    if len(batch) != 25 or len({r["scene"] for r in batch}) != 25:
                        raise ValueError("Missing matched scene")
                    cells.append(
                        dict(
                            method=method,
                            group=group,
                            yaw=yaw,
                            level=level,
                            **summarize(batch),
                        )
                    )
    save_csv(out / "metrics/cells.csv", cells)
    for field, title, norm in [
        ("success@5px", "Success within 5 px (%)", Normalize(0, 100)),
        ("median_corner_err", "Median corner error (px)", LogNorm(0.05, 20)),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), layout="constrained")
        fig.suptitle(f"PolyHaven50    /    {title}", fontsize=18)
        for i, method in enumerate(METHODS):
            for j, group in enumerate(("VI", "VC")):
                data = np.array(
                    [
                        r[field]
                        for r in cells
                        if r["method"] == method and r["group"] == group
                    ]
                ).reshape(5, 5)
                ax = axes[i, j]
                if field.startswith("success"):
                    data *= 100
                img = ax.imshow(
                    data,
                    aspect="auto",
                    norm=norm,
                    cmap="viridis" if j == 0 else "cividis",
                )
                ax.set_xticks(
                    range(5),
                    (
                        ["-2", "-1", "0", "+1", "+2"]
                        if j == 0
                        else ["Warm ++", "Warm", "Neutral", "Cool", "Cool ++"]
                    ),
                )
                ax.set_yticks(range(5), [5, 10, 15, 20, 25])
                ax.set_ylabel("Absolute yaw (degrees)")
                ax.set_title(
                    method.upper()
                    + "   /   "
                    + ("Exposure (EV)" if j == 0 else "Color cast")
                )
                for (y, x), v in np.ndenumerate(data):
                    ax.text(
                        x,
                        y,
                        f"{v:.0f}" if field.startswith("success") else f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if norm(v) < 0.56 else "#101520",
                    )
        fig.supxlabel(
            "25 scenes per cell    /    Center column uses the original rotations",
            fontsize=10,
        )
        fig.savefig(
            out
            / "plots"
            / ("success.png" if field.startswith("success") else "error.png"),
            dpi=145,
        )
        plt.close(fig)


def gallery(rows, out):
    """An offline gallery with relative paths for both the folder and the ZIP."""
    entries = {}
    for r in rows:
        pid = r["pid"]
        folder = "_".join(r["group"])
        entry = entries.setdefault(
            pid,
            dict(
                id=pid,
                path=f"comparisons/{folder}/{pid}.jpg",
                **{
                    k: r[k]
                    for k in (
                        "group",
                        "split",
                        "scene",
                        "target",
                        "yaw_abs",
                        "ev",
                        "cast",
                    )
                },
            ),
        )
        err = r["corner_err"]
        entry[r["method"]] = round(err, 4) if np.isfinite(err) else None
    if any(
        not (out / e["path"]).is_file() or not set(METHODS) <= e.keys()
        for e in entries.values()
    ):
        raise ValueError("Unpaired result or missing comparison image")
    page = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PolyHaven50 | 環境光與視角</title>
<style>
body{margin:2% auto;width:94%;font:16px system-ui;background:#0e1921;color:#f5f9fb}
select,button{border:1px solid #496873;border-radius:6px;background:#182c37;color:white;padding:8px;margin:4px 5px 4px 0}
select{max-width:82vw}img{width:100%}a,#info{color:#75e0ca}h1{font-size:23px}
</style>
<h1>PolyHaven50 ・ 影像對齊</h1>
<p>V 視角　I 曝光　C 色偏　　 <a href="plots/summary.png">單因素比較</a>　<a href="plots/success.png">成功率</a>　<a href="plots/error.png">四角誤差</a>　<a href="metrics/summary.csv">統計表</a></p>
<div id="filters"></div>
<select id="order"><option value="">按場景</option><option value="sift">SIFT 誤差由大到小</option><option value="orb">ORB 誤差由大到小</option></select>
<button id="prev">←</button><select id="choice"></select><button id="next">→</button><button id="clear">重設</button>
<p id="info"></p><a id="zoom"><img id="pic" alt="影像比較"></a>
<p>上排 SIFT，下排 ORB。灰色為未重疊區域。點圖查看原尺寸。</p>
<script>
const rows=DATA, el=id=>document.getElementById(id);
let list=[];
const keys={group:'所有實驗',split:'所有分組',scene:'所有場景',yaw_abs:'所有水平角度',ev:'所有曝光',cast:'所有色偏'};
for(let [key,title] of Object.entries(keys)){
 let sel=document.createElement('select');sel.id=key;sel.add(new Option(title,''));
 let levels=[...new Set(rows.map(r=>r[key]))].sort((a,b)=>typeof a==='number'?a-b:a.localeCompare(b));
 for(let v of levels)sel.add(new Option(v,v));
 sel.onchange=refresh;el('filters').append(sel);
}
function show(){
 let i=el('choice').selectedIndex,r=list[i];
 el('zoom').hidden=!r;
 if(!r){el('info').textContent='這組條件沒有配對，請重設或調整篩選。';return}
 el('info').textContent=(i+1)+' / '+list.length+'　'+r.split+'　'+r.yaw_abs+'°　'+r.ev+' EV　'+r.cast+'　四角誤差 (px)　SIFT '+(r.sift??'失敗')+'　ORB '+(r.orb??'失敗');
 el('pic').src=el('zoom').href=r.path
}
function refresh(){
 list=rows.filter(r=>Object.keys(keys).every(k=>el(k).value===''||String(r[k])===el(k).value));
 let m=el('order').value;
 list.sort((a,b)=>m?(b[m]??Infinity)-(a[m]??Infinity):a.id.localeCompare(b.id));
 el('choice').replaceChildren(...list.map(r=>new Option(r.id)));show()
}
function step(d){if(list.length){el('choice').selectedIndex=(el('choice').selectedIndex+d+list.length)%list.length;show()}}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
el('choice').onchange=show;el('order').onchange=refresh;
el('clear').onclick=()=>{for(let key of [...Object.keys(keys),'order'])el(key).value='';refresh()};
refresh()</script></html>"""
    data = json.dumps(list(entries.values()), allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("DATA", data), encoding="utf-8")


def report(out):
    rows = read_rows(out)
    save_csv(out / "metrics/combined.csv", rows)
    summary = []
    for split in ["all", "tune", "validation"]:
        for group in [*COUNTS, "all"]:
            for method in METHODS:
                batch = [
                    r
                    for r in rows
                    if r["method"] == method
                    and group in ("all", r["group"])
                    and split in ("all", r["split"])
                ]
                summary.append(
                    dict(split=split, group=group, method=method, **summarize(batch))
                )
    save_csv(out / "metrics/summary.csv", summary)
    for method in METHODS:
        save_csv(
            out / "metrics" / f"{method}.csv",
            [r for r in rows if r["method"] == method],
        )
    heatmaps(rows, out)
    gallery(rows, out)
    # Only package the report's own files, never other datasets or past archives.
    files = [out / "index.html"]
    files.extend(
        out / "plots" / name for name in ("success.png", "error.png", "summary.png")
    )
    files.extend(
        out / "metrics" / f"{name}.csv"
        for name in (*METHODS, "cells", "summary", "combined")
    )
    files.extend(
        out / "comparisons" / "_".join(r["group"]) / (r["pid"] + ".jpg")
        for r in rows
        if r["method"] == "sift"
    )
    temporary = out / "gallery.zip.tmp"
    with ZipFile(temporary, "w") as archive:
        for path in files:
            archive.write(path, path.relative_to(out))
    temporary.replace(out / "gallery.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/polyhaven50"))
    report(parser.parse_args().out)
