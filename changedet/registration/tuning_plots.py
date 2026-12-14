"""Plot search results and the paired validation measurements without rerunning models."""

import argparse
import csv
import json
from zipfile import ZipFile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tune import BASE, FEATURES, RATIOS, THRESHOLDS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plots(out):
    dest = out / "plots"
    dest.mkdir(exist_ok=True)
    grid = read(out / "grid.csv")
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), layout="constrained", sharey=True)
    fig.suptitle(
        "Grid search   /   Success within 5 px (%) on 260 tuning pairs", fontsize=16
    )
    for ax, (method, n) in zip(axes, [(m, n) for m in FEATURES for n in FEATURES[m]]):
        cells = {
            (float(r["ratio"]), int(r["ransac_px"])): 100 * float(r["success@5px"])
            for r in grid
            if r["method"] == method and int(r["nfeatures"]) == n
        }
        matrix = np.array([[cells[r, t] for r in RATIOS] for t in THRESHOLDS])
        ax.imshow(matrix, cmap="viridis", vmin=60, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if v < 82 else "#11252b",
                fontsize=9,
            )
        ax.set_xticks(range(5), [f"{r:.2f}" for r in RATIOS])
        ax.set_yticks(range(4), THRESHOLDS)
        ax.set_title(method.upper() + "  /  " + (str(n) if n else "all features"))
        ax.set_xlabel("Lowe ratio")
    axes[0].set_ylabel("RANSAC threshold (px)")
    fig.savefig(dest / "search.png", dpi=150)
    plt.close(fig)

    rows = read(out / "summary.csv")
    groups = ["all", "V", "I", "C", "VI", "VC", "VIC", "yaw25"]
    labels = ["All", "V", "I", "C", "V+I", "V+C", "V+I+C", "25°"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), layout="constrained")
    fig.suptitle(
        "PolyHaven50    /    Validation on 290 pairs from 10 scenes", fontsize=17
    )
    for i, method in enumerate(BASE):
        for j, (key, factor, title) in enumerate(
            [
                ("success@5px", 100, "Success within 5 px (%)"),
                ("median_corner_err", 1, "Median corner error (px)"),
                ("mean_time_s", 1000, "Mean runtime (ms)"),
            ]
        ):
            ax = axes[i, j]
            for shift, setting, color in [
                (-0.18, "baseline", "#486782"),
                (0.18, "candidate", "#dd7028"),
            ]:
                by_group = {
                    r["group"]: float(r[key]) * factor
                    for r in rows
                    if r["method"] == method and r["setting"] == setting
                }
                ax.bar(
                    np.arange(len(groups)) + shift,
                    [by_group[g] for g in groups],
                    width=0.36,
                    color=color,
                    label=setting.title(),
                )
            ax.set_xticks(range(len(groups)), labels, fontsize=9)
            ax.set_title(method.upper() + "   /   " + title)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["right", "top"]].set_visible(False)
            if j == 0:
                ax.set_ylim(0, 105)
    axes[1, 0].legend(loc="lower left")
    fig.supxlabel(
        "V = viewpoint     I = exposure     C = color cast     25° = subset across all groups at 25° absolute yaw",
        fontsize=10,
    )
    fig.savefig(dest / "validation.png", dpi=150)
    plt.close(fig)


def package(out):
    """Build a standalone browser gallery of improvements and regressions."""
    entries = {}
    for r in read(out / "validation.csv"):
        path = "comparisons/" + "_".join(r["group"]) + "/" + r["pid"] + ".jpg"
        if not (out / path).is_file():
            raise FileNotFoundError(path)
        entry = entries.setdefault(
            r["pid"], dict(path=path, group=r["group"], id=r["pid"])
        )
        entry[r["method"] + "_" + r["setting"]] = float(r["corner_err"])
    html = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>Step 6 | PolyHaven50</title>
<style>body{width:94%;margin:2% auto;background:#11232d;color:#e0f2fa;font:16px system-ui}a,#info{color:#75e0ca}select,button{max-width:80vw;background:#1c3747;color:white;border:1px solid #7da0bc;padding:8px;border-radius:5px}img{width:100%}</style>
<h2>PolyHaven50 ・ 參數驗證</h2>
<p><a href="plots/search.png">參數搜尋</a>　<a href="plots/validation.png">驗證結果</a>　<a href="summary.csv">統計表</a></p>
<select id="group"><option value="">全部條件</option><option>V</option><option>I</option><option>C</option><option>VI</option><option>VC</option><option>VIC</option></select>
<select id="order"><option value="">場景順序</option><option value="1">ORB 改善最多</option><option value="-1">ORB 退步最多</option></select>
<button id="prev">←</button><select id="choice"></select><button id="next">→</button>
<p id="info"></p><a id="zoom"><img id="pic" alt="四列影像對齊結果"></a>
<script>
const data=DATA,el=id=>document.getElementById(id);let list=[];
function show(){const i=el('choice').selectedIndex,r=list[i];
el('info').textContent=(i+1)+' / '+list.length+'　平均四角誤差 (px)　'+['sift','orb'].map(m=>m.toUpperCase()+'  '+r[m+'_baseline'].toFixed(2)+' → '+r[m+'_candidate'].toFixed(2)).join('　');
el('pic').src=el('zoom').href=r.path}
function refresh(){const g=el('group').value,d=+el('order').value;
list=data.filter(r=>!g||g===r.group);const delta=r=>r.orb_baseline-r.orb_candidate;
list.sort((a,b)=>d?d*(delta(b)-delta(a)):a.id.localeCompare(b.id));
el('choice').replaceChildren(...list.map(r=>new Option(r.id)));show()}
function move(k){el('choice').selectedIndex=(el('choice').selectedIndex+k+list.length)%list.length;show()}
el('group').onchange=el('order').onchange=refresh;el('choice').onchange=show;
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);refresh()</script></html>"""
    (out / "index.html").write_text(
        html.replace("DATA", json.dumps(list(entries.values()))), encoding="utf-8"
    )

    files = [
        out / f
        for f in (
            "grid.csv",
            "summary.csv",
            "tune_cases.csv",
            "validation.csv",
            "corner_errors.npz",
            "selected.json",
            "candidates.json",
            "index.html",
            "plots/search.png",
            "plots/validation.png",
        )
    ]
    files.extend(out / e["path"] for e in entries.values())
    with ZipFile(out / "step6.zip", "w") as z:
        for file in files:
            z.write(file, file.relative_to(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/tuning"))
    path = parser.parse_args().out
    plots(path)
    package(path)
