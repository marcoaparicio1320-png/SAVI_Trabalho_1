"""Visualization helpers.

Two back-ends:
* Open3D (interactive, for local use):  show_open3d(...)
* Matplotlib (static, works headless):  plot_matplotlib(...)

Both build from the same inputs so later stages can reuse them for
segmentations: a list of cuboids, points, and an integer label per point.
"""

from __future__ import annotations

import numpy as np

from .constants import FACE_NAMES, N_FACES

# Colour-blind-friendly categorical palette (Okabe-Ito + extras); grey for "none/outlier".
PALETTE = np.array(
    [
        [0.000, 0.447, 0.698],  # blue
        [0.902, 0.624, 0.000],  # orange
        [0.000, 0.620, 0.451],  # green
        [0.800, 0.475, 0.655],  # purple-pink
        [0.337, 0.706, 0.914],  # sky
        [0.835, 0.369, 0.000],  # vermillion
        [0.941, 0.894, 0.259],  # yellow
        [0.400, 0.400, 0.400],  # dark grey
    ]
)
OUTLIER_COLOUR = np.array([0.75, 0.75, 0.75])


def label_colours(labels: np.ndarray) -> np.ndarray:
    """Map integer labels to RGB; label < 0 means outlier/unassigned."""
    labels = np.asarray(labels)
    cols = np.tile(OUTLIER_COLOUR, (len(labels), 1))
    ok = labels >= 0
    cols[ok] = PALETTE[labels[ok] % len(PALETTE)]
    return cols


# ----------------------------------------------------------------------------
# Open3D
# ----------------------------------------------------------------------------
def o3d_wireframe(cuboid: Cuboid, colour=(0, 0, 0)):
    import open3d as o3d

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(cuboid.corners()),
        lines=o3d.utility.Vector2iVector(cuboid.edges()),
    )
    ls.colors = o3d.utility.Vector3dVector(np.tile(colour, (12, 1)))
    return ls


def o3d_face_normals(cuboid: Cuboid, length=None, faces=None, colour=(0.8, 0.1, 0.1)):
    """Line segments from each face centre along its outward normal."""
    import open3d as o3d

    faces = np.arange(N_FACES) if faces is None else np.asarray(faces)
    if length is None:
        length = 0.4 * cuboid.half_extents.min()
    c = cuboid.face_centers()[faces]
    n = cuboid.face_normals()[faces]
    pts = np.vstack([c, c + length * n])
    k = len(faces)
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=o3d.utility.Vector2iVector(np.stack([np.arange(k), np.arange(k) + k], 1)),
    )
    ls.colors = o3d.utility.Vector3dVector(np.tile(colour, (k, 1)))
    return ls


def o3d_point_cloud(points, colours=None, normals=None):
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, float)))
    if colours is not None:
        pc.colors = o3d.utility.Vector3dVector(np.asarray(colours, float))
    if normals is not None:
        pc.normals = o3d.utility.Vector3dVector(np.asarray(normals, float))
    return pc


def show_open3d(
    cuboids,
    points=None,
    labels=None,
    show_normals=True,
    show_axes=True,
    window_name="cuboid_seg",
):
    """Open an interactive Open3D window. Needs a display (not available headless)."""
    import open3d as o3d

    geoms = []
    if points is not None:
        cols = label_colours(labels) if labels is not None else None
        geoms.append(o3d_point_cloud(points, cols))
    for i, c in enumerate(cuboids):
        geoms.append(o3d_wireframe(c, PALETTE[i % len(PALETTE)] * 0.6))
        if show_normals:
            geoms.append(o3d_face_normals(c))
    if show_axes:
        scale = max(c.half_extents.max() for c in cuboids) if cuboids else 1.0
        geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=scale))
    o3d.visualization.draw_geometries(geoms, window_name=window_name)


# ----------------------------------------------------------------------------
# Matplotlib
# ----------------------------------------------------------------------------
def _set_equal_3d(ax, pts):
    lo, hi = pts.min(0), pts.max(0)
    mid, rad = (lo + hi) / 2, (hi - lo).max() / 2
    for setter, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        setter(m - rad, m + rad)
    ax.set_box_aspect((1, 1, 1))


def draw_cuboid_mpl(
    ax,
    cuboid: Cuboid,
    colour="k",
    normals=True,
    face_labels=False,
    lw=1.2,
    normal_len=None,
):
    C = cuboid.corners()
    for a, b in cuboid.edges():
        ax.plot(*C[[a, b]].T, color=colour, lw=lw)
    if normals or face_labels:
        ctr, nrm = cuboid.face_centers(), cuboid.face_normals()
        L = normal_len or 0.5 * cuboid.half_extents.min()
        for f in range(N_FACES):
            if normals:
                ax.quiver(
                    *ctr[f],
                    *(L * nrm[f]),
                    color="crimson",
                    lw=1.2,
                    arrow_length_ratio=0.25,
                )
            if face_labels:
                ax.text(
                    *(ctr[f] + 1.35 * L * nrm[f]),
                    FACE_NAMES[f],
                    fontsize=8,
                    ha="center",
                    va="center",
                )


def plot_matplotlib(
    ax,
    cuboids,
    points=None,
    colours=None,
    s=2,
    title=None,
    normals=True,
    face_labels=False,
):
    pts_for_limits = [c.corners() for c in cuboids]
    if points is not None:
        ax.scatter(
            *np.asarray(points).T, c=colours, s=s, depthshade=False, linewidths=0
        )
        pts_for_limits.append(points)
    for i, c in enumerate(cuboids):
        draw_cuboid_mpl(ax, c, colour="k", normals=normals, face_labels=face_labels)
    _set_equal_3d(ax, np.vstack(pts_for_limits))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    if title:
        ax.set_title(title, fontsize=10)


# ----------------------------------------------------------------------------
# Segmentation results (Stages 2–6)
# ----------------------------------------------------------------------------
def _subsample(n, max_points, seed=0):
    if n <= max_points:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))


def plot_segmentation_mpl(
    ax, points, labels, cuboids, title=None, max_points=15000, normals=False, s=1.5
):
    """Points coloured by box (grey = outlier) + box wireframes."""
    idx = _subsample(len(points), max_points)
    cols = label_colours(np.asarray(labels)[idx])
    ax.scatter(*np.asarray(points)[idx].T, c=cols, s=s, depthshade=False, linewidths=0)
    for k, c in enumerate(cuboids):
        draw_cuboid_mpl(
            ax, c, colour=PALETTE[k % len(PALETTE)] * 0.55, normals=normals, lw=1.4
        )
    _set_equal_3d(ax, np.asarray(points)[idx])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    if title:
        ax.set_title(title, fontsize=10)


def visualize_segmentation(
    points,
    result,
    backend="matplotlib",
    path=None,
    view=None,
    show_normals=False,
    title=None,
):
    """Show the final segmentation of a SegmentationResult.

    backend="matplotlib": static figure (saved to `path` if given, else shown)
    backend="open3d"    : interactive window (needs a display)
    """
    if backend == "open3d":
        show_open3d(
            result.cuboids, points, labels=result.labels, show_normals=show_normals
        )
        return None
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    plot_segmentation_mpl(
        ax,
        points,
        result.labels,
        result.cuboids,
        normals=show_normals,
        title=title
        or f"{result.n_boxes} boxes, {int(np.sum(result.labels < 0))} outliers (grey)",
    )
    if view:
        ax.view_init(*view)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


def plot_pipeline(points, result, path=None, view=None, gt_labels=None):
    """Four panels: input, planar patches, initial boxes, final segmentation
    (+ a panel with reference labels `gt_labels`, if given)."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 4.8))
    init_labels = result.history[0].labels if result.history else None
    panels = [
        ("Input point cloud", None, []),
        (f"Planar patches ({len(result.patches)})", result.patch_labels, []),
        (
            f"Initial boxes ({len(result.initial_cuboids)})",
            init_labels,
            result.initial_cuboids,
        ),
        (f"Final: {result.n_boxes} boxes", result.labels, result.cuboids),
    ]
    if gt_labels is not None:
        panels.insert(1, ("Ground truth", gt_labels, []))
    for i, (t, lab, cubs) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1, projection="3d")
        if lab is None and i == 0:
            idx = _subsample(len(points), 15000)
            ax.scatter(*points[idx].T, c="0.4", s=1, depthshade=False, linewidths=0)
            _set_equal_3d(ax, points[idx])
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])
            ax.set_title(t, fontsize=10)
        else:
            plot_segmentation_mpl(
                ax,
                points,
                lab if lab is not None else -np.ones(len(points), int),
                cubs,
                title=t,
            )
        if view:
            ax.view_init(*view)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


def plot_iterations(points, result, which=None, path=None, view=None, ncols=4):
    """Grid of Lloyd snapshots (assignment + boxes at the start of each iteration)."""
    import matplotlib.pyplot as plt

    H = result.history
    which = which if which is not None else list(range(len(H)))
    which = [w if w >= 0 else len(H) + w for w in which]
    nrows = int(np.ceil(len(which) / ncols))
    fig = plt.figure(figsize=(4.4 * ncols, 4.2 * nrows))
    for i, w in enumerate(which):
        snap = H[w]
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        plot_segmentation_mpl(
            ax,
            points,
            snap.labels,
            snap.cuboids,
            max_points=8000,
            title=f"{snap.stage} it {snap.iteration}  (sigma x{snap.sigma_used / result.sigma:.1f})\n"
            f"J = {snap.objective:.0f}",
        )
        if view:
            ax.view_init(*view)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def plot_objective(result, ax=None, path=None):
    """Objective J across all Lloyd iterations (all rounds, in order)."""
    import matplotlib.pyplot as plt

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
    J = [s.objective for s in result.history]
    stages = [s.stage for s in result.history]
    ax.plot(range(len(J)), J, "-o", ms=3.5, color=PALETTE[0], lw=1.5)
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            ax.axvline(i - 0.5, color="0.7", lw=1, ls="--")
            ax.text(i - 0.4, max(J), stages[i], fontsize=8, va="top", color="0.35")
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Lloyd iteration (all rounds)")
    ax.set_ylabel("objective J")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=130)
            plt.close(fig)
    return ax


def browse_iterations(points, result):
    """Interactive Open3D window to step through the Lloyd history.
    Keys:  N = next snapshot,  B = previous,  F = final result,  Q/Esc = quit."""
    import open3d as o3d

    frames = [
        (s.labels, s.cuboids, f"{s.stage} it {s.iteration} J={s.objective:.0f}")
        for s in result.history
    ] + [(result.labels, result.cuboids, "final")]
    state = {"i": 0}
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="cuboid_seg: N/B to browse iterations")
    pc = o3d_point_cloud(points)

    def draw():
        labels, cubs, name = frames[state["i"]]
        vis.clear_geometries()
        pc.colors = o3d.utility.Vector3dVector(label_colours(labels))
        vis.add_geometry(pc, reset_bounding_box=state["i"] == 0)
        for k, c in enumerate(cubs):
            vis.add_geometry(
                o3d_wireframe(c, PALETTE[k % len(PALETTE)] * 0.6),
                reset_bounding_box=False,
            )
        print(f"[{state['i'] + 1}/{len(frames)}] {name}")

    def step(d):
        def cb(_):
            state["i"] = int(np.clip(state["i"] + d, 0, len(frames) - 1))
            draw()
            return False

        return cb

    def last(_):
        state["i"] = len(frames) - 1
        draw()
        return False

    vis.register_key_callback(ord("N"), step(+1))
    vis.register_key_callback(ord("B"), step(-1))
    vis.register_key_callback(ord("F"), last)
    draw()
    vis.run()
    vis.destroy_window()
