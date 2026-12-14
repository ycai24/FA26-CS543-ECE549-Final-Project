"""Verify Step 8 estimates, then render HPatches figures without refitting."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from ..datasets import HPatchesDataset
from ..geometry import corner_error, warp_to_ref
from .compare import grid_error
from ._methods import METHODS
from .synthetic_report import LABELS, summarize
from .tune import save_csv
from .visualize import difference

GROUPS = {"v": "Viewpoint", "i": "Illumination", "all": "All"}
W, HEIGHT = 512, 384


def tile(image):
    """Fit a preview into one cell without stretching portrait or unequal inputs."""
    h, w = image.shape[:2]
    scale = min(W / w, HEIGHT / h, 1)
    width, height = round(w * scale), round(h * scale)
    x, y = (W - width) // 2, (HEIGHT - height) // 2
    result = np.full((HEIGHT, W, 3), 24, np.uint8)
    result[y : y + height, x : x + width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA
    )
    return result


HEADER = 88


def panel(ref, tgt, method, H, error, grid):
    """Show independent per-pair decisions above the four original panels."""
    row = np.full((HEIGHT + HEADER, 4 * W, 3), 24, np.uint8)
    row[:48] = (23, 44, 60)
    cv2.putText(row, LABELS[method], (12, 33), 0, 0.86, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(
        row,
        "Pass threshold: 5 px",
        (3 * W + 12, 32),
        0,
        0.70,
        (196, 215, 229),
        1,
        cv2.LINE_AA,
    )
    for i, (label, score) in enumerate([("Corner", error), ("Visible grid", grid)], 1):
        passed = H is not None and score <= 5
        color = (96, 228, 193) if passed else (255, 156, 129)
        value = f"{score:.2f} px" if H is not None and np.isfinite(score) else "N/A"
        text = f"{label}: {value}  {'PASS' if passed else 'FAIL'}"
        scale = min(0.76, (W - 25) / cv2.getTextSize(text, 0, 1, 2)[0][0])
        cv2.putText(row, text, (i * W + 12, 32), 0, scale, color, 2, cv2.LINE_AA)
    titles = [
        "Reference",
        "Target",
        "Aligned target",
        "Absolute difference  |  0 - 255",
    ]
    for i, title in enumerate(titles):
        cv2.putText(
            row,
            title,
            (W * i + 10, HEADER - 13),
            0,
            0.65,
            (233, 233, 233),
            1,
            cv2.LINE_AA,
        )
    row[HEADER:, :W] = tile(ref)
    row[HEADER:, W : 2 * W] = tile(tgt)
    if H is None:
        for i in (2, 3):
            cv2.putText(
                row,
                "Registration failed",
                (i * W + 95, HEADER + HEIGHT // 2),
                0,
                1,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )
    else:
        aligned, valid = warp_to_ref(tgt, H, ref.shape)
        values = np.rint(difference(ref, aligned)).astype(np.uint8)
        diff = cv2.applyColorMap(values, cv2.COLORMAP_MAGMA)[:, :, ::-1]
        aligned[~valid] = 180
        diff[~valid] = 180
        row[HEADER:, 2 * W : 3 * W] = tile(aligned)
        row[HEADER:, 3 * W :] = tile(diff)
    return row


def collect(data, out):
    cv2.setNumThreads(1)
    ds = HPatchesDataset(data)
    rows = []
    for j, s in enumerate(ds):
        scene = s.meta["sequence"]
        if s.meta["k"] == 2:
            records = json.loads(
                (out / "metrics/estimates" / (scene + ".json")).read_text()
            )
            lookup = {(r["pid"], r["method"]): r for r in records}
            if len(lookup) != 15 or len(records) != 15:
                raise ValueError(scene)
        path = out / "comparisons" / s.set[-1].upper() / (s.pid + ".jpg")
        path.parent.mkdir(exist_ok=True, parents=True)
        panels = []
        for method in METHODS:
            record = lookup[s.pid, method].copy()
            H = record.pop("H")
            H = np.asarray(H) if H is not None else None
            err = corner_error(H, s.H_gt, *s.tgt.shape[1::-1])
            grid = grid_error(H, s)
            if not np.isclose(err, float(record["corner_err"])) or not np.isclose(
                grid, float(record["grid_px"])
            ):
                raise ValueError(s.pid)
            record.update(
                comparison=path.relative_to(out).as_posix(),
                corner_err=err,
                grid_px=grid,
                corner_pass_5px=err <= 5,
                grid_pass_5px=grid <= 5,
            )
            rows.append(record)
            panels.append(panel(s.ref, s.tgt, method, H, err, grid))
        # Always refresh titles and replace the old image only after a full write.
        image = cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR)
        tmp = path.with_suffix(".tmp.jpg")
        if not cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 84]):
            raise OSError(path)
        tmp.replace(path)
        if (j + 1) % 50 == 0:
            print(j + 1, "pairs verified", flush=True)
    save_csv(out / "metrics/per_pair.csv", rows)
    return rows


def score_summary(rows):
    """Use identical denominators for both metrics, including missing models."""
    stats = summarize(rows)
    for threshold in (1, 3, 5, 10):
        count = sum(
            not r["reg_failed"] and float(r["grid_px"]) <= threshold for r in rows
        )
        stats[f"grid_success@{threshold}px"] = count / len(rows)
        if threshold == 5:
            stats["grid_passed5"] = count
    return stats


def tables(rows, out):
    summary = []
    for group in GROUPS:
        for method in METHODS:
            subset = [
                r
                for r in rows
                if r["method"] == method and group in ("all", r["group"])
            ]
            stats = score_summary(subset)
            summary.append(
                dict(
                    group=group,
                    method=method,
                    **stats,
                    no_model=sum(r["reg_failed"] for r in subset),
                    median_ms=1000
                    * float(np.median([r["reg_time_s"] for r in subset])),
                )
            )
    save_csv(out / "metrics/summary.csv", summary)
    per_scene = []
    for scene in sorted({r["scene"] for r in rows}):
        for method in METHODS:
            subset = [r for r in rows if r["scene"] == scene and r["method"] == method]
            per_scene.append(dict(scene=scene, method=method, **score_summary(subset)))
    save_csv(out / "metrics/scenes.csv", per_scene)
    return summary


def plot(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = out / "plots"
    dest.mkdir(exist_ok=True)
    colors = ["#087b79", "#76678c", "#cf531e"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for line, prefix, metric in zip(axes, ("", "grid_"), ("Corner", "Visible grid")):
        for ax, (g, label) in zip(line, GROUPS.items()):
            for (m, name), color, marker in zip(LABELS.items(), colors, "os^"):
                r = next(r for r in summary if r["group"] == g and r["method"] == m)
                x = [1, 3, 5, 10]
                ax.plot(
                    x,
                    [100 * r[f"{prefix}success@{v}px"] for v in x],
                    color=color,
                    linewidth=2.4,
                    marker=marker,
                    label=name,
                )
            ax.set(
                xticks=x,
                ylim=(0, 105),
                xlabel=f"{metric} error threshold (px)",
                title=f"{label}  /  {r['n']} pairs",
            )
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["right", "top"]].set_visible(False)
        line[0].set_ylabel("Successful pairs (%)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.suptitle(
        "HPatches   /   Registration success at native resolution", fontsize=17
    )
    fig.savefig(dest / "success.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, (key, title, factor) in zip(
        axes,
        [
            ("median_corner_err", "Median corner error (px)", 1),
            ("median_grid_px", "Median visible grid error (px)", 1),
            ("mean_time_s", "Mean registration time (ms)", 1000),
        ],
    ):
        for i, ((m, name), color) in enumerate(zip(LABELS.items(), colors)):
            subset = [r for r in summary if r["method"] == m]
            vals = [r[key] * factor for r in subset]
            bars = ax.barh(
                np.arange(3) + (i - 1) * 0.24, vals, 0.22, color=color, label=name
            )
            ax.bar_label(
                bars, fmt="%.1f" if factor > 1 else "%.2f", padding=4, fontsize=9
            )
        ax.set_yticks(range(3), list(GROUPS.values()))
        ax.set_title(title)
        ax.margins(x=0.25)
        ax.invert_yaxis()
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.suptitle("HPatches   /   Geometric accuracy and runtime", fontsize=17)
    fig.savefig(dest / "summary.png", dpi=150)
    plt.close(fig)


def gallery(rows, out):
    entries = {}
    for r in rows:
        e = entries.setdefault(
            r["pid"],
            dict(path=r["comparison"], pid=r["pid"], group=r["group"], k=r["target"]),
        )
        for key, column in (("corner", "corner_err"), ("grid", "grid_px")):
            err = float(r[column])
            e.setdefault(key, {})[r["method"]] = err if np.isfinite(err) else None
    page = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPatches | Step 8</title>
<style>
body{margin:2% auto;width:94%;background:#10212b;color:#eff4f8;font:16px system-ui}
select,button{background:#193644;color:white;border:1px solid #567985;padding:8px;border-radius:5px;max-width:80vw;margin:3px}
a,#info{color:#7ce1cd} img{width:100%}h2{font-size:23px}
</style>
<h2>HPatches ・ 影像對齊</h2>
<p><a href="plots/success.png">成功率</a>　<a href="plots/summary.png">誤差與時間</a>　<a href="metrics/summary.csv">統計表</a>　<a href="metrics/per_pair.csv">逐筆資料</a></p>
<select id="group"><option value="">所有場景</option><option value="v">視角變化</option><option value="i">光線變化</option></select>
<select id="frame"><option value="">全部 Target</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option></select>
<select id="metric"><option value="grid">可見網格誤差</option><option value="corner">四角誤差</option></select>
<select id="order"><option value="different">兩種指標判定不同</option><option value="" selected>依場景排序</option><option value="sift">SIFT 誤差最大</option><option value="orb">原始 ORB 誤差最大</option><option value="orb_tuned">調參 ORB 誤差最大</option><option value="better">ORB 調參後達標</option><option value="worse">ORB 調參後未達標（原本達標）</option></select>
<button id="prev">←</button><select id="item"></select><button id="next">→</button>
<p id="info"></p><a id="zoom"><img id="pic" alt="對齊比較"></a>
<p>由上至下為 SIFT、原始 ORB、調參 ORB。灰色為未重疊區域。兩種誤差均以原始解析度計算，平均誤差 ≤ 5 px 為 PASS。可見網格只採用真實轉換後落在 Reference 內的點。未取得矩陣時顯示 N/A 並計為 FAIL。</p>
<script>
const pairs=DATA,el=id=>document.getElementById(id);
let list=[];
function show(){
 const i=el('item').selectedIndex,r=list[i];el('zoom').hidden=!r;
 if(!r){el('info').textContent='沒有符合條件的配對';return}
 const fmt=v=>v==null?'N/A':v.toFixed(2);
 const pair=m=>fmt(r.corner[m])+' / '+fmt(r.grid[m]);
 el('info').textContent=(i+1)+' / '+list.length+'　四角 / 可見網格 (px)　SIFT '+pair('sift')+'　ORB '+pair('orb')+'　ORB tuned '+pair('orb_tuned');
 el('pic').src=el('zoom').href=r.path}
function refresh(){const g=el('group').value,k=el('frame').value,m=el('order').value;
 list=pairs.filter(r=>(!g||r.group===g)&&(!k||r.k===Number(k)));
 const metric=el('metric').value,score=(r,key)=>r[metric][key]??Infinity;
 if(m==='different')list=list.filter(r=>Object.keys(r.grid).some(key=>((r.grid[key]??Infinity)<=5)!==((r.corner[key]??Infinity)<=5)));
 else if(m==='better')list=list.filter(r=>score(r,'orb')>5&&score(r,'orb_tuned')<=5);
 else if(m==='worse')list=list.filter(r=>score(r,'orb')<=5&&score(r,'orb_tuned')>5);
 else if(m)list.sort((a,b)=>score(b,m)-score(a,m));
 el('item').replaceChildren(...list.map(r=>new Option(r.pid)));show()}
function step(n){if(list.length){el('item').selectedIndex=(el('item').selectedIndex+n+list.length)%list.length;show()}}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
el('item').onchange=show;el('group').onchange=el('frame').onchange=el('order').onchange=el('metric').onchange=refresh;refresh()
</script></html>"""
    payload = json.dumps(list(entries.values()), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (out / "index.html").write_text(page.replace("DATA", payload), encoding="utf-8")
    files = [
        out / "index.html",
        *(out / "metrics").rglob("*.json"),
        *(out / "metrics").glob("*.csv"),
        *(out / "plots").glob("*.png"),
    ]
    files.extend(out / e["path"] for e in entries.values())
    with ZipFile(out / "step8.zip", "w") as z:
        for p in files:
            z.write(p, p.relative_to(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/hpatches-sequences-release")
    )
    parser.add_argument("--out", type=Path, default=Path("results/hpatches"))
    args = parser.parse_args()
    rows = collect(args.data, args.out)
    summary = tables(rows, args.out)
    plot(summary, args.out)
    gallery(rows, args.out)
