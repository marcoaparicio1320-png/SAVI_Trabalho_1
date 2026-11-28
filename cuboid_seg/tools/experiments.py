"""Reproduce the results table of the Relatório (section 11).

    python tools/experiments.py                      # Rust, all cores
    python tools/experiments.py --threads 1
    python tools/experiments.py --backend python     # the pure-Python sub-library (slow)
    python tools/experiments.py --scenes 8           # fewer scenes (2 of each size)

Protocol
--------
Scenes: random clusters of 1-4 touching boxes (the same number of each), built by
cuboid_seg.synthetic.random_cluster (edges 12-50 cm, standing on the floor, against
each other or stacked). Cloud: 40 000 points/m2 on every face, contact and floor
points removed, 2 mm Gaussian noise, 1% uniform outliers. Each condition changes one
thing relative to the reference (beta = 12.25 x 1000) on the same box configurations.

Metrics: boxes found = boxes in the truth; point accuracy = box points in the right
box after Hungarian matching (median / worst scene); median centre / rotation / edge
error over the matched boxes (rotation modulo the 24 box symmetries, edge = largest
side-length error); share of true boxes found with all edges within 1 cm; mean time.

Writes a Markdown table to stdout and the raw numbers to experiments.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

import cuboid_seg
from cuboid_seg import SegmentationParams
from cuboid_seg.metrics import box_errors, label_accuracy, match_boxes
from cuboid_seg.synthetic import random_cluster, touching_boxes_cloud

REF = 12.25 * 1000
CONDITIONS = [
    ("β por omissão (1837,5)", dict(), dict()),
    ("Referência: β = 12 250", dict(box_penalty=REF), dict()),
    ("Ruído de 1 mm", dict(box_penalty=REF), dict(noise_sigma=0.001)),
    ("Ruído de 5 mm", dict(box_penalty=REF), dict(noise_sigma=0.005)),
    ("5% de outliers", dict(box_penalty=REF), dict(outlier_fraction=0.05)),
    ("Metade da densidade", dict(box_penalty=REF), dict(density=20000.0)),
]


def run(n_scenes: int, backend: str, threads: int | None, seed: int = 1000):
    per_size = max(1, n_scenes // 4)
    configs = []
    for i in range(4 * per_size):
        n_boxes = 1 + i // per_size
        configs.append(random_cluster(np.random.default_rng(seed + i), n_boxes))
    rows = []
    for name, pkw, ckw in CONDITIONS:
        n_ok, accs, centre, rot, edge, edge_ok, n_true, times, npts = (
            0,
            [],
            [],
            [],
            [],
            0,
            0,
            [],
            [],
        )
        for i, boxes in enumerate(configs):
            P, L = touching_boxes_cloud(
                boxes, np.random.default_rng(seed + 100 + i), **ckw
            )
            t = time.perf_counter()
            r = cuboid_seg.segment_cuboids(
                P,
                SegmentationParams(**pkw),
                backend=backend,
                threads=threads,
                history=False,
            )
            times.append(time.perf_counter() - t)
            npts.append(len(P))
            n_ok += r.n_boxes == len(boxes)
            accs.append(label_accuracy(L, r.labels))
            n_true += len(boxes)
            for a, b in match_boxes(boxes, r.cuboids):
                e = box_errors(boxes[a], r.cuboids[b])
                centre.append(e["center_error"])
                rot.append(e["rotation_error_deg"])
                edge.append(e["size_error"])
                edge_ok += e["size_error"] < 0.01
        row = dict(
            condition=name,
            boxes_ok=n_ok,
            scenes=len(configs),
            acc_median=statistics.median(accs),
            acc_worst=min(accs),
            centre_mm=1000 * statistics.median(centre),
            rot_deg=statistics.median(rot),
            edge_mm=1000 * statistics.median(edge),
            edges_1cm=edge_ok / n_true,
            time_mean=statistics.mean(times),
            points_mean=statistics.mean(npts),
        )
        rows.append(row)
        print(
            f"  {name:<26} {n_ok}/{len(configs)}  {100 * row['acc_median']:.1f}% / "
            f"{100 * row['acc_worst']:.1f}%  {row['time_mean']:.2f} s",
            flush=True,
        )
    return rows


def markdown(rows, backend, threads) -> str:
    who = "Rust" if backend == "rust" else "Python puro"
    lines = [
        f"| Condição | Caixas certas | Pontos bem atribuídos, mediana / pior | "
        f"Erro mediano: centro / rotação / aresta | Caixas com arestas a < 1 cm | "
        f"Tempo médio ({who}{', ' + str(threads) + ' threads' if backend == 'rust' else ''}) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['boxes_ok']}/{r['scenes']} | "
            f"{100 * r['acc_median']:.1f}% / {100 * r['acc_worst']:.1f}% | "
            f"{r['centre_mm']:.1f} mm / {r['rot_deg']:.2f}° / {r['edge_mm']:.1f} mm | "
            f"{100 * r['edges_1cm']:.0f}% | {r['time_mean']:.2f} s |".replace(".", ",")
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scenes", type=int, default=16)
    ap.add_argument("--backend", choices=["rust", "python"], default="rust")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="experiments.json")
    a = ap.parse_args()
    threads = a.threads or cuboid_seg.get_num_threads()
    rows = run(a.scenes, a.backend, threads)
    print()
    print(markdown(rows, a.backend, threads))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(backend=a.backend, threads=threads, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
