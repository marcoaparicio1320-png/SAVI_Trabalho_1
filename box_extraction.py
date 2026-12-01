import json
from pathlib import Path
from contextlib import contextmanager

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from scipy.spatial import cKDTree
from skimage.color import deltaE_ciede2000, rgb2lab

from cuboid_seg import SegmentationParams, segment_cuboids, visualization


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int32)

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def rgb_to_lab(rgb):
    """rgb: (N,3) in [0,255] -> Lab (N,3), L in [0,100]."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.ascontiguousarray(arr.reshape(-1, 1, 3))
    return rgb2lab(arr).reshape(-1, 3)


def fit_ridge(ab_k):
    mu = ab_k.mean(axis=0)
    cov = np.cov(ab_k.T)
    evals, evecs = np.linalg.eigh(cov)
    direction = evecs[:, -1]  # principal axis
    extent = np.sqrt(max(evals[-1], 1e-9))  # std along it
    # project points onto the line to get along-line range
    t = (ab_k - mu) @ direction
    return mu, direction, extent, t.min(), t.max()


def split_by_color(
    cloud: o3d.geometry.PointCloud,
    downsample_size: float | None = 0.02,
    min_cluster_size: int = 100,
    min_samples: int = None,
    dE_merge_thresh: float = 10.0,
    should_plot: bool = False,
    r3d_factor=2.5,
    verbose: bool = False,
    show_3d: bool = False,
):

    # 1. Downsample
    if downsample_size is not None:
        down_sampled_cloud = cloud.voxel_down_sample(downsample_size)
    else:
        down_sampled_cloud = cloud
    if show_3d:
        o3d.visualization.draw_geometries([down_sampled_cloud])
    lab = rgb_to_lab(np.asarray(down_sampled_cloud.colors) * 255.0)

    # 2. HDBSCAN on ab (2D)
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        core_dist_n_jobs=-1,
    )
    classes = model.fit_predict(lab[:, 1:])
    if verbose:
        n_cls = classes.max() + 1
        n_noise = int((classes < 0).sum())
        print(
            f"[colour-seg] HDBSCAN: {n_cls} colour classes, "
            f"{n_noise} noise pts in subsample"
        )

    # ---- 2b. absorb noise into nearest real colour class (in ab) ----
    real = classes >= 0
    tree_ab = cKDTree(lab[real, 1:])
    _, nn = tree_ab.query(lab[~real, 1:], k=1)
    classes[~real] = classes[real][nn[:]]

    # ---- 2c. merge perceptually-close classes (CIEDE2000) ----
    K = classes.max() + 1
    if K > 1:
        centroids = np.array([np.median(lab[classes == k], axis=0) for k in range(K)])
        centroids[:, 0] = 50.0  # optional; try with L first
        dE = deltaE_ciede2000(centroids[:, None, :], centroids[None, :, :])
        uf = UnionFind(K)
        for i in range(K):
            for j in range(i + 1, K):
                if dE[i, j] < dE_merge_thresh:
                    uf.union(i, j)
        roots = np.array([uf.find(k) for k in range(K)])
        _, classes = np.unique(roots[classes], return_inverse=True)
        if verbose:
            print(f"[colour-seg] after ΔE merge: {classes.max() + 1} classes")

        K = classes.max() + 1
        ab = lab[:, 1:3]  # ridge lives in ab

        # ridge-merge parameters (tune these; they have geometric meaning)
        q_lo, q_hi = 0.005, 0.995  # robust extremes (your 1%/99% idea)
        min_pts = 20  # skip classes too small for a stable PCA
        parallel_cos = 0.9  # max angle between ridge directions
        perp_eps = 2.0  # ab units; how far off-line still counts as same ridge
        along_gap_eps = 3.0  # ab units; empty space allowed between ridge ends

        ridges = []
        for k in range(K):
            pts = ab[classes == k]
            if len(pts) < min_pts:
                ridges.append(None)
                continue
            mu = pts.mean(axis=0)
            cov = np.cov(pts.T)
            evals, evecs = np.linalg.eigh(cov)
            d = evecs[:, -1]  # principal direction
            if d[0] < 0:  # canonical sign so cosines are comparable
                d = -d
            t = (pts - mu) @ d
            t_lo = float(np.quantile(t, q_lo))
            t_hi = float(np.quantile(t, q_hi))
            aniso = evals[-1] / max(evals[0], 1e-9)  # high = line-like, ~1 = blob
            ridges.append(
                dict(mu=mu, d=d, t_lo=t_lo, t_hi=t_hi, aniso=aniso, n=len(pts))
            )

        n_line_like = sum(1 for r in ridges if r is not None and r["aniso"] > 3.0)
        n_valid = sum(1 for r in ridges if r is not None)
        if verbose:
            print(
                f"[colour-seg] {n_line_like}/{n_valid} classes are line-like (aniso > 3)"
            )

        uf = UnionFind(K)
        for i in range(K):
            if ridges[i] is None:
                continue
            for j in range(i + 1, K):
                if ridges[j] is None:
                    continue
                ri, rj = ridges[i], ridges[j]

                # 1) parallel?
                if abs(ri["d"] @ rj["d"]) < parallel_cos:
                    continue

                # common axis (both directions already sign-canonical)
                cd = ri["d"] + rj["d"]
                nn_ = np.linalg.norm(cd)
                if nn_ < 1e-9:
                    continue
                cd = cd / nn_

                # 2) collinear? perpendicular offset of rj's centroid from ri's line
                delta = rj["mu"] - ri["mu"]
                perp = delta - (delta @ cd) * cd
                if np.linalg.norm(perp) > perp_eps:
                    continue

                # 3) contiguous? along-axis gap between quantile extents
                origin = 0.5 * (ri["mu"] + rj["mu"])

                def interval(r):
                    p_lo = r["mu"] + r["t_lo"] * r["d"]
                    p_hi = r["mu"] + r["t_hi"] * r["d"]
                    a = (p_lo - origin) @ cd
                    b = (p_hi - origin) @ cd
                    return (min(a, b), max(a, b))

                a_i, b_i = interval(ri)
                a_j, b_j = interval(rj)
                gap = max(0.0, max(a_i, a_j) - min(b_i, b_j))
                if gap < along_gap_eps:
                    uf.union(i, j)

        roots = np.array([uf.find(k) for k in range(K)])
        _, classes = np.unique(roots[classes], return_inverse=True)
        if verbose:
            print(
                f"[colour-seg] after ridge merge: {classes.max() + 1} classes "
                f"(parallel_cos={parallel_cos}, perp_eps={perp_eps}, gap_eps={along_gap_eps})"
            )

    if should_plot:
        plot_class_colours(lab, classes)
    # ---- 4. propagate segments to full cloud by 3D NN ----
    points_downsampled = down_sampled_cloud.points
    points_original = np.asarray(cloud.points)
    tree3d = cKDTree(points_downsampled)
    _, nn = tree3d.query(points_original, k=1)
    labels = classes[nn]
    return labels


def plot_class_colours(lab, classes, verbose=False):
    """
    lab     : (N, 3) full Lab per subsample point
    classes : (N,)   class id per subsample point (>= 0)
    """
    K = classes.max() + 1
    centroids = np.array([np.median(lab[classes == k], axis=0) for k in range(K)])
    counts = np.bincount(classes, minlength=K)

    # Lab -> sRGB for display
    from skimage.color import lab2rgb

    rgb_disp = np.clip(lab2rgb(centroids[None, :, :])[0], 0, 1)  # (K, 3)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- (1) colour strip, one patch per class ---
    ax = axes[0]
    for k in range(K):
        ax.add_patch(plt.Rectangle((k, 0), 1, 1, color=rgb_disp[k]))
        ax.text(
            k + 0.5, -0.15, f"{k}\nn={counts[k]}", ha="center", va="top", fontsize=7
        )
    ax.set_xlim(0, K)
    ax.set_ylim(-0.4, 1)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.set_title("median colour per class")

    # --- (2) ab scatter with centroids ---
    ax = axes[1]
    ax.scatter(lab[:, 1], lab[:, 2], c=rgb_disp[classes], s=2, alpha=0.4)
    ax.scatter(centroids[:, 1], centroids[:, 2], c="black", s=40, marker="x")
    for k in range(K):
        ax.annotate(
            str(k),
            (centroids[k, 1], centroids[k, 2]),
            fontsize=9,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("a")
    ax.set_ylabel("b")
    ax.set_title("ab distribution, X = class centroids")

    plt.tight_layout()

    # --- (3) print pairwise ΔE2000 for the classes, sorted ---
    if verbose:
        dE = deltaE_ciede2000(centroids[:, None, :], centroids[None, :, :])
        iu = np.triu_indices(K, k=1)
        pairs = sorted(zip(dE[iu], iu[0], iu[1]))
        print("\npairwise ΔE2000 (ascending):")
        for d, i, j in pairs:
            print(f"  {i:3d} vs {j:3d}: {d:6.2f}")
    return fig


def show_color_classes(points, labels):
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    rng = np.random.default_rng(0)
    palette = rng.uniform(0.2, 1.0, (len(uniq), 3))
    lut = {c: palette[i] for i, c in enumerate(uniq)}
    colors = np.array([lut[c] for c in labels])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd])


@contextmanager
def collect_figures(sink: list, enabled: bool = True):
    """Collect the matplotlib figures created inside the block into `sink`.

    Nothing is shown: the caller decides what to do with them (show, save, close).
    """
    before = set(plt.get_fignums())
    try:
        yield sink
    finally:
        if enabled:
            sink.extend(plt.figure(n) for n in plt.get_fignums() if n not in before)


def extract_boxes(
    cloud: o3d.geometry.PointCloud,
    should_plot: bool = False,
    verbose: bool = False,
    show_3d: bool = False,
):
    """Extract one cuboid per box from a (merged) point cloud.

    should_plot  build the matplotlib figures and return them (never shown here)
    verbose      print progress and per-box details
    show_3d      open the blocking Open3D windows (single-scene debugging only)

    Returns (cuboids, figures). The cuboids are in the same frame as `cloud`.
    """
    figures = []
    log = print if verbose else (lambda *args, **kwargs: None)

    # 1. Clean outliers once on the full scene
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # 2. Segment by color
    with collect_figures(figures, enabled=should_plot):
        labels = split_by_color(
            cloud, should_plot=should_plot, verbose=verbose, show_3d=show_3d
        )
    if show_3d:
        show_color_classes(cloud.points, labels)

    all_cuboids = []

    for label in np.unique(labels):
        cluster_idx = np.flatnonzero(labels == label)
        cluster = cloud.select_by_index(cluster_idx)

        # Adaptive voxel downsampling: aim for ~10k–15k points per cluster
        # (auto-scales voxel size from the cluster's bounding box diagonal)
        # diag = np.linalg.norm(cluster.get_max_bound() - cluster.get_min_bound())
        # voxel_size = max(diag / 120.0, 1e-4)
        # cluster = cluster.voxel_down_sample(voxel_size)

        pts = np.asarray(cluster.points)
        n_pts = len(pts)
        # print(f"\n--- Cluster {label}: {n_pts} points (voxel={voxel_size:.4f}) ---")

        # Skip clusters too small to form a valid cuboid
        if n_pts < 150:
            log(f"Skipping cluster {label} (fewer than 150 points)")
            continue

        seed = int(np.random.default_rng().integers(0, 2**63))
        beta = max(1837.5, 12.25 * 0.035 * n_pts)
        params = SegmentationParams(
            box_penalty=beta,
            sigma_floor_spacing=0.6,
            patch_dist_sigmas=5.0,  # default 3.0: makes each planar patch thicker so a face won't split in two
            patch_angle_deg=22.0,  # default 15.0: absorbs gentle depth-sensor curvature across a face
            stall_patience=3,
            extent_percentile=1.0,
            near_fraction=0.0,
            seed=seed,
        )
        result = segment_cuboids(pts, params)

        # from cuboid_seg.visualization import browse_iterations
        # browse_iterations(pts, result)

        # Inspect pipeline log, scales, and detected boxes
        for line in result.log:
            log(" ", line)
        for k, box in enumerate(result.cuboids):
            n_box_pts = int(np.sum(result.labels == k))
            log(
                f"  Box {k}: dims={np.round(box.dimensions, 4)}, center={np.round(box.center, 4)}, pts={n_box_pts}"
            )

        all_cuboids.extend(result.cuboids)

        if show_3d:
            o3d.visualization.draw_geometries([cluster])
        if should_plot:
            with collect_figures(figures):
                visualization.plot_pipeline(pts, result)

    return all_cuboids, figures


def save_cuboids_to_json(cuboids, filepath: str = "cuboids.json") -> None:
    data = []
    for i, box in enumerate(cuboids):
        # Handle both `rotation` (3x3 matrix) or `quaternion` if present
        rot = np.asarray(box.rotation)
        data.append(
            {
                "id": i,
                "center": np.asarray(box.center).tolist(),  # [x, y, z]
                "dimensions": np.asarray(box.dimensions).tolist(),  # [dx, dy, dz]
                "rotation_matrix": rot.tolist(),  # 3x3 rotation matrix
            }
        )

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"Saved {len(data)} cuboids to {filepath}")


def main():
    file_name = [
        "merged.ply",
        "merged_stress.ply",
        "merged_2iguais.ply",
        "merged_3cores.ply",
    ]
    cloud_path = Path(__file__).parent / "nuvens_teste" / file_name[3]

    point_cloud = o3d.io.read_point_cloud(cloud_path)
    o3d.visualization.draw_geometries([point_cloud])

    boxes, figures = extract_boxes(
        point_cloud, should_plot=True, verbose=True, show_3d=True
    )
    plt.show()

    output_path = Path(__file__).parent / "detected_boxes.json"
    save_cuboids_to_json(boxes, output_path)


if __name__ == "__main__":
    main()
