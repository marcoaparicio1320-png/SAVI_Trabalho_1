"""Error and benchmark report: Python vs Rust implementations of cuboid_seg.

    python tools/report.py                    # full report (about 20 scenes)
    python tools/report.py --quick            # 4 scenes, to check that everything runs
    python tools/report.py --threads 1,2,4    # Rust on 1, 2 and 4 threads

The Rust library must be installed (pip install . / maturin develop --release).

Options:
    --out DIR          output folder (default: report/)
    --threads LIST     Rust thread counts to benchmark, comma-separated (default: 1,<all cores>);
                       the largest one is also used for the pytest run
    --py-repeats N     timed runs of the pure-Python pipeline per scene (default 1)
    --rs-repeats N     timed runs of each Rust configuration per scene (default 3)
    --no-python        skip the pure-Python sub-library (Rust only; no comparison)
    --no-tests         do not run pytest
    --no-gallery       no segmentation thumbnails (faster)

What it does
------------
1. Runs the test suite (tests/test_cuboid_seg.py on both implementations, tests/test_rust.py
   for the Rust library), with --threads, and records each test's result, time and message.
2. Builds synthetic scenes with known boxes (the test scenes, noise / outlier /
   unit / density variants, and random clusters of 1-4 touching boxes) and segments
   each one with the pure-Python sub-library and with Rust on each thread count.
3. Measures, per scene and implementation: run time, number of boxes, label
   accuracy, centre / size / rotation errors of the boxes, outliers, objective J,
   any exception; and how much Rust and Python agree with each other.
4. Writes report/report.html (self-contained, charts embedded), results.json and
   results.csv.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import html
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cuboid_seg  # noqa: E402
from cuboid_seg import Cuboid, SegmentationParams  # noqa: E402
from cuboid_seg.metrics import compare_boxes, label_accuracy, label_agreement  # noqa: E402
from cuboid_seg.synthetic import place_on_face, random_cluster, touching_boxes_cloud  # noqa: E402

# ----------------------------------------------------------------------------------------
# Colours (reference data-viz palette; light surface)
# ----------------------------------------------------------------------------------------
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#167e6c"]
IMPL_COLOURS: dict = {}  # filled in main(): "Python", "Rust (1 thread)", "Rust (k threads)"


def rust_name(n: int) -> str:
    return f"Rust ({n} thread{'s' if n > 1 else ''})"


STAGE_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STAGES = ["preprocessing", "patches", "initialization", "lloyd", "number_of_boxes"]
STAGE_NAMES = {
    "preprocessing": "pré-processamento",
    "patches": "patches planares",
    "initialization": "inicialização",
    "lloyd": "Lloyd",
    "number_of_boxes": "nº de caixas",
}
MULTIVIEW = dict(box_penalty=12.25 * 1000)

# Thresholds that turn a measurement into a reported problem.
MIN_ACCURACY = 0.98
MIN_AGREEMENT = 0.99
MAX_CENTER_ERR_REL = 0.05  # x largest true side length
MAX_ROT_ERR_DEG = 3.0


# ----------------------------------------------------------------------------------------
# Scenes
# ----------------------------------------------------------------------------------------
def _three_boxes():
    A = Cuboid.from_rotvec([0, 0, 0.15], [0, 0, 0.4], [0.20, 0.15, 0.15])
    B = place_on_face(A, 0, [0.12, 0.10, 0.10], offset=(0.0, -0.05))
    C = place_on_face(A, 4, [0.10, 0.08, 0.06], spin_deg=25, offset=(-0.05, 0.02))
    return [A, B, C]


def build_scenes(quick: bool) -> list[dict]:
    """Each scene: name, points, true labels, true boxes, params, scale (largest side)."""
    scenes = []

    def add(name, boxes, rng_seed, params=None, scale=1.0, **cloud_kw):
        P, L = touching_boxes_cloud(boxes, np.random.default_rng(rng_seed), **cloud_kw)
        true = [
            Cuboid(b.center * scale, b.rotation, b.half_extents * scale) for b in boxes
        ]
        scenes.append(
            dict(
                name=name,
                points=P * scale,
                labels=L,
                boxes=true,
                params=SegmentationParams(**(params or {})),
                size=float(max(b.dimensions.max() for b in true)),
            )
        )

    single = Cuboid.from_rotvec([0, 0, 0.15], [0.1, -0.2, 0.7], [0.25, 0.18, 0.15])
    three = _three_boxes()
    add("1 caixa (sem chão)", [single], 2, floor_z=None)
    add("3 caixas (exemplo)", three, 0, MULTIVIEW)
    if not quick:
        add("2 caixas encostadas", three[:2], 3, MULTIVIEW)
        add("3 caixas, em mm", three, 0, MULTIVIEW, scale=1000.0)
        add("3 caixas, ruído 4 mm", three, 4, MULTIVIEW, noise_sigma=0.004)
        add("3 caixas, 5% outliers", three, 5, MULTIVIEW, outlier_fraction=0.05)
        add("3 caixas, densidade ×0.5", three, 6, MULTIVIEW, density=20000.0)
        add("3 caixas, densidade ×2", three, 7, MULTIVIEW, density=80000.0)
    n_random = 2 if quick else 12
    for i in range(n_random):
        n_boxes = 1 + i % 4
        rng = np.random.default_rng(100 + i)
        boxes = random_cluster(rng, n_boxes)
        add(
            f"aleatória {i + 1}: {len(boxes)} caixa{'s' if len(boxes) > 1 else ''}",
            boxes,
            200 + i,
            MULTIVIEW,
        )
    return scenes


# ----------------------------------------------------------------------------------------
# Running and measuring
# ----------------------------------------------------------------------------------------
def run_impl(impl: str, scene: dict, repeats: int, threads: int | None) -> dict:
    """Segment a scene `repeats` times with one implementation; measure the last result."""
    times, rec, result = (
        [],
        {"impl": impl, "scene": scene["name"], "status": "ok"},
        None,
    )
    try:
        for _ in range(repeats):
            t = time.perf_counter()
            if impl == "Python":
                result = cuboid_seg.segment_cuboids(
                    scene["points"], scene["params"], backend="python"
                )
            else:
                result = cuboid_seg.segment_cuboids(
                    scene["points"], scene["params"], threads=threads, history=False
                )
                rec["threads"] = result.threads
            times.append(time.perf_counter() - t)
        rec["stage_times"] = dict(result.timings)
    except Exception as e:  # noqa: BLE001
        rec["status"] = "erro"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
        return rec, None
    rec["time_min"] = min(times)
    rec["time_median"] = statistics.median(times)
    rec["times"] = times
    L = scene["labels"]
    rec["n_points"] = len(scene["points"])
    rec["n_boxes"] = result.n_boxes
    rec["n_true"] = len(scene["boxes"])
    rec["accuracy"] = label_accuracy(L, result.labels)
    rec["outliers"] = int(np.sum(result.labels < 0))
    rec["objective"] = float(result.objective)
    rec["sigma"] = float(result.sigma)
    rec["spacing"] = float(result.spacing)
    cmp = compare_boxes(scene["boxes"], result.cuboids)
    rec["count_ok"] = cmp["count_ok"]
    rec["center_err"] = cmp["max_center_error"] / scene["size"]
    rec["size_err"] = cmp["max_size_error"] / scene["size"]
    rec["rot_err_deg"] = cmp["max_rotation_error_deg"]
    return rec, result


def problems_of(rec: dict) -> list[str]:
    if rec["status"] != "ok":
        return [f"exceção: {rec['error']}"]
    out = []
    if not rec["count_ok"]:
        out.append(f"{rec['n_boxes']} caixas encontradas, {rec['n_true']} reais")
    if rec["accuracy"] < MIN_ACCURACY:
        out.append(f"exatidão dos rótulos {rec['accuracy']:.3f} < {MIN_ACCURACY}")
    if rec["count_ok"] and rec["center_err"] > MAX_CENTER_ERR_REL:
        out.append(f"erro do centro {100 * rec['center_err']:.1f}% do tamanho")
    if rec["count_ok"] and rec["rot_err_deg"] > MAX_ROT_ERR_DEG:
        out.append(f"erro de rotação {rec['rot_err_deg']:.1f}°")
    return out


def run_tests(out_dir: Path, threads: int) -> list[dict]:
    """Run pytest (with --threads) and read back its JUnit XML report."""
    xml_path = out_dir / "pytest.xml"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        str(ROOT / "tests"),
        f"--junitxml={xml_path}",
        "-p",
        "no:cacheprovider",
        "--threads",
        str(threads),
    ]
    print("  " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tests = []
    if not xml_path.is_file():
        return [
            dict(
                suite="pytest",
                name="(execução)",
                outcome="erro",
                time=0.0,
                message=(proc.stdout + proc.stderr)[-3000:],
            )
        ]
    for tc in ET.parse(xml_path).getroot().iter("testcase"):
        cls, name = tc.get("classname", ""), tc.get("name", "")
        if "test_rust" in cls:
            suite = "Rust (bindings)"
        elif "[rust]" in name:
            suite = "Rust"
        elif "[python]" in name:
            suite = "Python"
        else:
            suite = "—"
        outcome, msg = "passou", ""
        for tag, label in (
            ("failure", "falhou"),
            ("error", "erro"),
            ("skipped", "ignorado"),
        ):
            el = tc.find(tag)
            if el is not None:
                outcome = label
                msg = (el.get("message") or "") + "\n" + (el.text or "")
        tests.append(
            dict(
                suite=suite,
                name=tc.get("name"),
                outcome=outcome,
                time=float(tc.get("time", 0)),
                message=msg.strip()[:3000],
            )
        )
    return tests


# ----------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------
def _style(ax, xgrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(TEXT)


def chart_times(records, scenes, impls) -> str:
    """Dot plot of the run time per scene (log scale), one row per scene."""
    names = [s["name"] for s in scenes]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(names) + 1.2))
    for impl in impls:
        xs, ys = [], []
        for i, n in enumerate(names):
            r = records.get((n, impl))
            if r and r["status"] == "ok":
                xs.append(r["time_min"])
                ys.append(i)
        ax.scatter(
            xs,
            ys,
            s=46,
            color=IMPL_COLOURS[impl],
            edgecolor="white",
            lw=2,
            label=impl,
            zorder=3,
        )
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("tempo de execução (s, escala log; melhor de N corridas)")
    _style(ax)
    ax.grid(axis="y", color="#f3f3f3", lw=0.8)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(impls))
    return _png(fig)


def chart_speedup(records, scenes, impls) -> str:
    """Speed-up of each Rust configuration over Python, per scene (bars from 0)."""
    names = [s["name"] for s in scenes]
    rust = [i for i in impls if i != "Python"]
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(names) + 1.2))
    height = 0.8 / len(rust)
    for k, impl in enumerate(rust):
        vals = []
        for n in names:
            p, r = records.get((n, "Python")), records.get((n, impl))
            ok = p and r and p["status"] == r["status"] == "ok"
            vals.append(p["time_min"] / r["time_min"] if ok else 0.0)
        y = np.arange(len(names)) - 0.4 + height * (k + 0.5)
        ax.barh(
            y,
            vals,
            height=height - 0.04,
            color=IMPL_COLOURS[impl],
            label=impl,
            zorder=3,
        )
        for yy, v in zip(y, vals):
            if v > 0:
                ax.text(v, yy, f" {v:.1f}×", va="center", fontsize=7.5, color=TEXT2)
    ax.axvline(1, color="#999999", lw=1, ls="--", zorder=2)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("aceleração face ao Python (tempo Python / tempo Rust)")
    _style(ax)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(rust))
    return _png(fig)


def chart_scaling(records, scenes, impls) -> str:
    """Run time against the number of points (log-log), one series per implementation."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for impl in impls:
        pts = [
            (r["n_points"], r["time_min"])
            for (n, i), r in records.items()
            if i == impl and r["status"] == "ok"
        ]
        if pts:
            x, y = zip(*sorted(pts))
            ax.scatter(
                x,
                y,
                s=40,
                color=IMPL_COLOURS[impl],
                edgecolor="white",
                lw=2,
                label=impl,
                zorder=3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("número de pontos")
    ax.set_ylabel("tempo (s)")
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _legend(ax, loc="upper left")
    return _png(fig)


def chart_stages(stage_totals: dict) -> str:
    """Total time per stage over all scenes: one horizontal stacked bar per implementation."""
    impls = list(stage_totals)
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(impls) + 1.3))
    for row, impl in enumerate(impls):
        left = 0.0
        for k, st in enumerate(STAGES):
            v = stage_totals[impl].get(st, 0.0)
            ax.barh(
                row,
                v,
                left=left,
                height=0.55,
                color=STAGE_COLOURS[k],
                edgecolor="white",
                lw=2,
                label=STAGE_NAMES[st] if row == 0 else None,
                zorder=3,
            )
            left += v
        ax.text(left, row, f"  {left:.1f} s", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(impls)), impls)
    ax.invert_yaxis()
    ax.set_xlabel("tempo total somado em todas as cenas (s)")
    _style(ax)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5)
    return _png(fig)


def chart_accuracy(records, scenes, impls) -> str:
    names = [s["name"] for s in scenes]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(names) + 1.2))
    offsets = np.linspace(-0.18, 0.18, len(impls))
    lo = 1.0
    for k, impl in enumerate(impls):
        xs, ys = [], []
        for i, n in enumerate(names):
            r = records.get((n, impl))
            if r and r["status"] == "ok":
                xs.append(100 * r["accuracy"])
                ys.append(i + offsets[k])
        lo = min([lo] + [x / 100 for x in xs])
        ax.scatter(
            xs,
            ys,
            s=40,
            color=IMPL_COLOURS[impl],
            edgecolor="white",
            lw=2,
            label=impl,
            zorder=3,
        )
    ax.axvline(100 * MIN_ACCURACY, color="#dc3c3d", lw=1, ls="--", zorder=2)
    ax.text(
        100 * MIN_ACCURACY,
        -0.9,
        f" limiar {100 * MIN_ACCURACY:.0f}%",
        fontsize=8,
        color=TEXT2,
        va="bottom",
    )
    ax.set_xlim(min(100 * lo - 1, 100 * MIN_ACCURACY - 1), 100.3)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("pontos de caixa na caixa certa (%)")
    _style(ax)
    ax.grid(axis="y", color="#f3f3f3", lw=0.8)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(impls))
    return _png(fig)


def chart_gallery(scenes, results) -> str:
    from cuboid_seg.visualization import plot_segmentation_mpl

    items = [
        (s, results.get(s["name"]))
        for s in scenes
        if results.get(s["name"]) is not None
    ]
    if not items:
        return ""
    ncols = 4
    nrows = int(np.ceil(len(items) / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 3.9 * nrows))
    for k, (s, r) in enumerate(items):
        ax = fig.add_subplot(nrows, ncols, k + 1, projection="3d")
        plot_segmentation_mpl(
            ax,
            s["points"],
            r.labels,
            r.cuboids,
            max_points=6000,
            s=1.0,
            title=f"{s['name']}\n{r.n_boxes} caixas (reais: {len(s['boxes'])})",
        )
    fig.tight_layout()
    return _png(fig)


# ----------------------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------------------
CSS = """
:root { color-scheme: light; --surface:#ffffff; --text:#191919; --text2:#666666; --line:#e6e6e6;
        --good:#0aac23; --warning:#fbb315; --critical:#dc3c3d; }
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--text);
       background: var(--surface); max-width: 1100px; margin: 2rem auto; padding: 0 1.2rem; }
h1 { font-size: 1.6rem; margin-bottom: .2rem; } h2 { margin-top: 2.4rem; font-size: 1.25rem;
     border-bottom: 1px solid var(--line); padding-bottom: .3rem; }
.sub { color: var(--text2); margin-top: 0; }
.tiles { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1.2rem 0; }
.tile { border: 1px solid var(--line); border-radius: 8px; padding: .8rem 1rem; min-width: 150px; }
.tile .v { font-size: 1.7rem; font-weight: 600; } .tile .l { color: var(--text2); font-size: .85rem; }
table { border-collapse: collapse; width: 100%; font-size: .85rem; margin: .6rem 0 1rem; }
th, td { text-align: left; padding: .32rem .5rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--text2); font-weight: 600; } td.n { text-align: right; font-variant-numeric: tabular-nums; }
.chip { display: inline-block; padding: 0 .45rem; border-radius: 999px; font-size: .8rem;
        border: 1px solid currentColor; white-space: nowrap; }
.ok { color: #0a7a1a; } .bad { color: var(--critical); } .warn { color: #8a5a00; } .skip { color: var(--text2); }
img { max-width: 100%; } details pre { white-space: pre-wrap; font-size: .75rem; background: #f6f6f6;
     padding: .6rem; border-radius: 6px; max-height: 300px; overflow: auto; }
.note { color: var(--text2); font-size: .85rem; }
"""


def chip(kind: str, text: str) -> str:
    icon = {"ok": "✓", "bad": "✗", "warn": "!", "skip": "–"}[kind]
    return f'<span class="chip {kind}">{icon} {html.escape(text)}</span>'


def fmt(v, spec=".3f", empty="—"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return empty
    return format(v, spec)


def build_html(info, tests, scenes, records, cross, impls, charts, stage_totals) -> str:
    e = html.escape
    out = [
        f"<!doctype html><html lang='pt'><head><meta charset='utf-8'>"
        f"<title>cuboid_seg: relatório de erros e benchmark</title><style>{CSS}</style></head><body>"
    ]
    out.append("<h1>cuboid_seg — relatório de erros e benchmark</h1>")
    out.append(
        f"<p class='sub'>pure Python vs Rust · {e(info['date'])} · {e(info['machine'])}</p>"
    )

    # ---- headline tiles
    n_fail_tests = sum(t["outcome"] in ("falhou", "erro") for t in tests)
    all_problems = [(n, i, p) for (n, i), r in records.items() for p in problems_of(r)]
    speed = [
        records[(s["name"], "Python")]["time_min"]
        / records[(s["name"], impls[-1])]["time_min"]
        for s in scenes
        if (s["name"], "Python") in records
        and (s["name"], impls[-1]) in records
        and records[(s["name"], "Python")]["status"]
        == records[(s["name"], impls[-1])]["status"]
        == "ok"
    ]
    agree = [c["agreement"] for c in cross.values() if c.get("agreement") is not None]
    tiles = [
        (
            f"{len(tests) - n_fail_tests}/{len(tests)}" if tests else "—",
            "testes a passar",
        ),
        (str(len(all_problems)), "problemas nas cenas"),
        (
            f"{statistics.median(speed):.1f}×" if speed else "—",
            f"aceleração mediana ({impls[-1]})",
        ),
        (f"{100 * min(agree):.2f}%" if agree else "—", "pior concordância Rust/Python"),
    ]
    out.append(
        "<div class='tiles'>"
        + "".join(
            f"<div class='tile'><div class='v'>{e(v)}</div><div class='l'>{e(l)}</div></div>"
            for v, l in tiles
        )
        + "</div>"
    )

    # ---- errors
    out.append("<h2>1. Erros encontrados</h2>")
    if not all_problems and not n_fail_tests:
        out.append(
            f"<p>{chip('ok', 'nenhum')} Todos os testes passaram e todas as cenas ficaram "
            f"dentro dos limiares (exatidão ≥ {100 * MIN_ACCURACY:.0f}%, nº de caixas certo, "
            f"centro ≤ {100 * MAX_CENTER_ERR_REL:.0f}% do tamanho, rotação ≤ {MAX_ROT_ERR_DEG}°).</p>"
        )
    else:
        out.append(
            "<table><tr><th>onde</th><th>implementação</th><th>problema</th></tr>"
        )
        for t in tests:
            if t["outcome"] in ("falhou", "erro"):
                out.append(
                    f"<tr><td>teste <code>{e(t['name'])}</code></td><td>{e(t['suite'])}</td>"
                    f"<td>{chip('bad', t['outcome'])} {e(t['message'].splitlines()[0] if t['message'] else '')}</td></tr>"
                )
        for n, i, p in all_problems:
            out.append(
                f"<tr><td>cena «{e(n)}»</td><td>{e(i)}</td><td>{chip('bad', 'erro')} {e(p)}</td></tr>"
            )
        out.append("</table>")
        out.append(
            f"<p class='note'>Limiares: exatidão ≥ {100 * MIN_ACCURACY:.0f}%, número de caixas "
            f"igual ao real, erro do centro ≤ {100 * MAX_CENTER_ERR_REL:.0f}% do maior lado, "
            f"erro de rotação ≤ {MAX_ROT_ERR_DEG}°.</p>"
        )
    for (n, i), r in records.items():
        if r["status"] != "ok":
            out.append(
                f"<details><summary>traceback: {e(i)} em «{e(n)}»</summary>"
                f"<pre>{e(r.get('traceback', ''))}</pre></details>"
            )

    # ---- tests
    out.append("<h2>2. Testes (pytest)</h2>")
    if not tests:
        out.append("<p class='note'>Não foram corridos (--no-tests).</p>")
    else:
        out.append(
            "<table><tr><th>suite</th><th>teste</th><th>resultado</th><th class='n'>tempo (s)</th></tr>"
        )
        for t in tests:
            kind = {"passou": "ok", "ignorado": "skip"}.get(t["outcome"], "bad")
            msg = (
                f"<details><summary>detalhes</summary><pre>{e(t['message'])}</pre></details>"
                if t["message"] and kind != "ok"
                else ""
            )
            out.append(
                f"<tr><td>{e(t['suite'])}</td><td><code>{e(t['name'])}</code>{msg}</td>"
                f"<td>{chip(kind, t['outcome'])}</td><td class='n'>{t['time']:.2f}</td></tr>"
            )
        out.append("</table>")

    # ---- accuracy
    out.append("<h2>3. Erros de segmentação por cena (vs verdade)</h2>")
    out.append(
        f"<img alt='exatidão dos rótulos por cena' src='data:image/png;base64,{charts['accuracy']}'>"
    )
    out.append(
        "<table><tr><th>cena</th><th>impl.</th><th class='n'>pontos</th><th class='n'>caixas</th>"
        "<th class='n'>exatidão</th><th class='n'>erro centro</th><th class='n'>erro tamanho</th>"
        "<th class='n'>erro rotação</th><th class='n'>outliers</th><th class='n'>J</th><th>estado</th></tr>"
    )
    for s in scenes:
        for impl in impls:
            r = records.get((s["name"], impl))
            if r is None:
                continue
            if r["status"] != "ok":
                out.append(
                    f"<tr><td>{e(s['name'])}</td><td>{e(impl)}</td><td colspan='8'>{e(r['error'])}</td>"
                    f"<td>{chip('bad', 'exceção')}</td></tr>"
                )
                continue
            probs = problems_of(r)
            st = (
                chip("ok", "ok")
                if not probs
                else chip("bad", f"{len(probs)} problema(s)")
            )
            out.append(
                f"<tr><td>{e(s['name'])}</td><td>{e(impl)}</td><td class='n'>{r['n_points']}</td>"
                f"<td class='n'>{r['n_boxes']}/{r['n_true']}</td><td class='n'>{100 * r['accuracy']:.2f}%</td>"
                f"<td class='n'>{fmt(100 * r['center_err'], '.2f')}%</td><td class='n'>{fmt(100 * r['size_err'], '.2f')}%</td>"
                f"<td class='n'>{fmt(r['rot_err_deg'], '.2f')}°</td><td class='n'>{r['outliers']}</td>"
                f"<td class='n'>{r['objective']:.0f}</td><td>{st}</td></tr>"
            )
    out.append(
        "</table><p class='note'>Erro do centro e do tamanho: o maior entre as caixas (emparelhadas "
        "pelo centro), em % do maior lado real. Rotação: módulo as 24 simetrias da caixa. "
        "Exatidão: fração dos pontos de caixa atribuídos à caixa certa.</p>"
    )

    # ---- agreement
    if cross:
        out.append("<h2>4. Concordância Rust ↔ Python</h2>")
        out.append(
            "<table><tr><th>cena</th><th class='n'>rótulos iguais</th><th class='n'>ΔJ relativo</th>"
            "<th class='n'>Δ centro (máx)</th><th class='n'>Δ tamanho (máx)</th>"
            "<th class='n'>Δ rotação (máx)</th><th class='n'>Δ spacing</th><th>estado</th></tr>"
        )
        for s in scenes:
            c = cross.get(s["name"])
            if not c:
                continue
            ok = c["agreement"] >= MIN_AGREEMENT and c["same_count"]
            out.append(
                f"<tr><td>{e(s['name'])}</td><td class='n'>{100 * c['agreement']:.2f}%</td>"
                f"<td class='n'>{c['rel_dJ']:.1e}</td><td class='n'>{fmt(100 * c['center'], '.3f')}%</td>"
                f"<td class='n'>{fmt(100 * c['size'], '.3f')}%</td><td class='n'>{fmt(c['rot'], '.3f')}°</td>"
                f"<td class='n'>{100 * c['rel_spacing']:.2f}%</td>"
                f"<td>{chip('ok', 'concordam') if ok else chip('warn', 'diferem')}</td></tr>"
            )
        out.append(
            "</table><p class='note'>As duas versões só diferem por arredondamentos e pela "
            "amostra aleatória usada para estimar o espaçamento (o gerador do Rust não é o do "
            "NumPy), por isso o spacing pode diferir ~1–2%.</p>"
        )

    # ---- benchmark
    out.append("<h2>5. Benchmark</h2>")
    out.append(
        f"<img alt='tempo por cena' src='data:image/png;base64,{charts['times']}'>"
    )
    if "speedup" in charts:
        out.append(
            f"<img alt='aceleração por cena' src='data:image/png;base64,{charts['speedup']}'>"
        )
    out.append(
        f"<img alt='tempo por etapa' src='data:image/png;base64,{charts['stages']}'>"
    )
    out.append(
        "<table><tr><th>etapa</th>"
        + "".join(f"<th class='n'>{e(i)} (s)</th>" for i in stage_totals)
        + "</tr>"
    )
    for st in STAGES:
        out.append(
            f"<tr><td>{STAGE_NAMES[st]}</td>"
            + "".join(
                f"<td class='n'>{stage_totals[i].get(st, 0.0):.2f}</td>"
                for i in stage_totals
            )
            + "</tr>"
        )
    out.append("</table>")
    out.append(
        f"<img alt='tempo vs número de pontos' src='data:image/png;base64,{charts['scaling']}'>"
    )
    out.append(
        "<table><tr><th>cena</th><th class='n'>pontos</th>"
        + "".join(f"<th class='n'>{e(i)} (s)</th>" for i in impls)
        + "</tr>"
    )
    for s in scenes:
        cells = []
        for impl in impls:
            r = records.get((s["name"], impl))
            cells.append(
                f"<td class='n'>{r['time_min']:.3f}</td>"
                if r and r["status"] == "ok"
                else "<td class='n'>—</td>"
            )
        out.append(
            f"<tr><td>{e(s['name'])}</td><td class='n'>{len(s['points'])}</td>{''.join(cells)}</tr>"
        )
    out.append("</table>")
    out.append(
        f"<p class='note'>Tempos: melhor de {info['py_repeats']} corrida(s) em Python e de "
        f"{info['rs_repeats']} em Rust, medidos à volta da chamada completa a "
        f"<code>segment_cuboids</code> (o Rust é chamado pelos bindings PyO3, no mesmo processo; "
        f"o histórico do Lloyd não é pedido). Tempos por etapa medidos dentro de cada "
        f"implementação.</p>"
    )

    if charts.get("gallery"):
        out.append("<h2>6. Segmentações (Rust)</h2>")
        out.append(
            f"<img alt='segmentações' src='data:image/png;base64,{charts['gallery']}'>"
        )

    out.append("<h2>Ambiente</h2><table>")
    for k, v in info.items():
        out.append(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>")
    out.append("</table></body></html>")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def _version(cmd):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=str(HERE / "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--py-repeats", type=int, default=1)
    ap.add_argument("--rs-repeats", type=int, default=3)
    ap.add_argument(
        "--threads",
        default=None,
        help="Rust thread counts, comma-separated (default: 1,<all cores>)",
    )
    ap.add_argument("--no-python", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-gallery", action="store_true")
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cuboid_seg.RUST_AVAILABLE:
        sys.exit(
            "The Rust extension is not built: run `pip install .` or `maturin develop --release`."
        )
    cores = cuboid_seg.max_threads()
    if a.threads:
        thread_list = sorted(
            {max(1, int(t)) for t in a.threads.split(",") if t.strip()}
        )
    else:
        thread_list = sorted({1, cores})
    impls = ([] if a.no_python else ["Python"]) + [rust_name(n) for n in thread_list]
    thread_of = {rust_name(n): n for n in thread_list}
    IMPL_COLOURS.clear()
    IMPL_COLOURS.update(
        {
            name: SERIES_COLOURS[i % len(SERIES_COLOURS)]
            for i, name in enumerate(["Python"] + [rust_name(n) for n in thread_list])
        }
    )
    info = {
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cuboid_seg": cuboid_seg.__version__,
        "rustc": _version(["rustc", "--version"]),
        "threads (Rust)": ", ".join(map(str, thread_list)) + f" (de {cores} núcleos)",
        "py_repeats": a.py_repeats,
        "rs_repeats": a.rs_repeats,
    }
    try:
        import scipy

        info["scipy"] = scipy.__version__
    except ImportError:
        pass

    tests = []
    if not a.no_tests:
        print("1/3 testes ...")
        tests = run_tests(out_dir, max(thread_list))
        print(
            f"    {sum(t['outcome'] == 'passou' for t in tests)}/{len(tests)} passaram"
        )

    print("2/3 cenas ...")
    scenes = build_scenes(a.quick)
    records, results_py, results_rs, cross = {}, {}, {}, {}
    for s in scenes:
        for impl in impls:
            reps = a.py_repeats if impl == "Python" else a.rs_repeats
            rec, res = run_impl(impl, s, max(reps, 1), thread_of.get(impl))
            records[(s["name"], impl)] = rec
            if impl == "Python":
                results_py[s["name"]] = res
            elif res is not None and impl == impls[-1]:
                results_rs[s["name"]] = res
            msg = (
                f"{rec['time_min']:7.3f} s  caixas {rec['n_boxes']}/{rec['n_true']}  "
                f"exatidão {100 * rec['accuracy']:.2f}%"
                if rec["status"] == "ok"
                else rec["error"]
            )
            print(f"    {s['name']:<32} {impl:<17} {msg}")
        py, rs = results_py.get(s["name"]), results_rs.get(s["name"])
        if py is not None and rs is not None:
            cmp = compare_boxes(py.cuboids, rs.cuboids)
            cross[s["name"]] = dict(
                agreement=label_agreement(py.labels, rs.labels),
                same_count=py.n_boxes == rs.n_boxes,
                rel_dJ=abs(py.objective - rs.objective) / max(abs(py.objective), 1e-12),
                center=cmp["max_center_error"] / s["size"],
                size=cmp["max_size_error"] / s["size"],
                rot=cmp["max_rotation_error_deg"],
                rel_spacing=abs(py.spacing - rs.spacing) / py.spacing,
            )

    print("3/3 gráficos e relatório ...")
    stage_totals = {}
    for impl in impls:
        tot = {st: 0.0 for st in STAGES}
        for (n, i), r in records.items():
            if i == impl and r["status"] == "ok":
                for st in STAGES:
                    tot[st] += r["stage_times"].get(st, 0.0)
        stage_totals[impl] = tot
    charts = {
        "times": chart_times(records, scenes, impls),
        "accuracy": chart_accuracy(records, scenes, impls),
        "stages": chart_stages(stage_totals),
        "scaling": chart_scaling(records, scenes, impls),
    }
    if "Python" in impls:
        charts["speedup"] = chart_speedup(records, scenes, impls)
    if not a.no_gallery:
        charts["gallery"] = chart_gallery(scenes, results_rs)

    (out_dir / "report.html").write_text(
        build_html(info, tests, scenes, records, cross, impls, charts, stage_totals),
        encoding="utf-8",
    )
    raw = {
        "info": info,
        "tests": tests,
        "runs": [
            {k: v for k, v in r.items() if k != "traceback"} for r in records.values()
        ],
        "agreement": cross,
    }
    (out_dir / "results.json").write_text(
        json.dumps(raw, indent=1, default=float), encoding="utf-8"
    )
    cols = [
        "scene",
        "impl",
        "status",
        "n_points",
        "n_true",
        "n_boxes",
        "accuracy",
        "center_err",
        "size_err",
        "rot_err_deg",
        "outliers",
        "objective",
        "time_min",
        "time_median",
        "error",
    ]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records.values():
            w.writerow(r)
    print(f"relatório: {out_dir / 'report.html'}")
    n_problems = sum(len(problems_of(r)) for r in records.values())
    n_failed = sum(t["outcome"] in ("falhou", "erro") for t in tests)
    return 1 if (n_problems or n_failed) else 0


if __name__ == "__main__":
    sys.exit(main())
