"""
União de nuvens de pontos (SAVI - Trabalho 1)

Porque é que a versão anterior falhava
--------------------------------------
A versão 3 recortava cada nuvem para ficar só com a mesa e as caixas e só depois
fazia o registo. Uma mesa retangular é simétrica (rodá-la 180° dá a mesma forma),
por isso o RANSAC encontrava muitas vezes a solução "ao contrário" (cena "mesa",
"caixa_3", "stress_test3"). Além disso, o registo em cadeia (1->0, 2->1, ...)
acumulava erro até à última nuvem.

O que esta versão faz
---------------------
1. Em cada nuvem encontra o chão, cuja normal dá a vertical. A nuvem passa para um
   "referencial de gravidade": z para cima e chão em z = 0.
2. O registo usa toda a sala, exceto o chão (mesa, caixas, móveis, paredes, poster),
   que é o que distingue uma vista da outra. O chão é retirado porque é um plano
   enorme e o ICP deslizava sobre ele.
3. Como as duas nuvens já têm a mesma vertical, só faltam 4 graus de liberdade:
   rotação em torno da vertical (yaw) e translação (x, y, z). O RANSAC precisa só de
   2 correspondências FPFH por hipótese, o que é muito mais robusto.
   As melhores hipóteses são refinadas com ICP e fica a que tem maior fitness.
4. São registados os pares vizinhos (i, i+1), incluindo o fecho do ciclo (n-1, 0),
   e opcionalmente (i, i+2). Os pares com fitness baixo são descartados.
5. Uma otimização de grafo de poses distribui o erro por todo o ciclo, em vez de o
   acumular na última nuvem.
6. Por fim, a mesa e as caixas são extraídas de cada nuvem (método da versão 3),
   transformadas para o referencial da câmara 0 e unidas.
   Também é guardada a cena completa unida.

Uso
---
    python UniaoPontos_4.py                       # cena definida em SCENE_PATH
    python UniaoPontos_4.py <pasta_da_cena>       # outra cena
    python UniaoPontos_4.py <pasta_scenes> --all  # todas as cenas da pasta
    python UniaoPontos_4.py ... --no-show         # não abre janelas

Se a cena tiver ground_truth.json, é impresso o erro de cada câmara.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

reg = o3d.pipelines.registration

# ---------------------------------------------------------------------------
# Parâmetros
# ---------------------------------------------------------------------------
SCENE_PATH = Path(
    r"C:\Users\marco\Desktop\UC\SAVI\SAVI_Trabalho_1\Trabalho1-prof"
    r"\simulator\scenes\Rel_3UC"
)

MERGE_VOXEL = 0.005  # 0.5 cm: nuvem final
FINE_VOXEL = 0.01  # 1 cm: ICP
COARSE_VOXEL = 0.03  # 3 cm: FPFH e RANSAC
OUTLIER_NB = 20
OUTLIER_STD = 2.0

FLOOR_DIST = 0.02  # distância ao plano do chão para um ponto contar como chão
ABOVE_FLOOR = 0.03  # pontos usados no registo: mais de 3 cm acima do chão
MAX_RANGE = 3.0  # ICP fino só com pontos a menos de 3 m da câmara (os mais longe têm mais ruído)

FPFH_NORMAL_RADIUS = COARSE_VOXEL * 2.5
FPFH_RADIUS = COARSE_VOXEL * 6

RANSAC_ITERS = 20000
RANSAC_DIST = 0.05  # distância de inlier no RANSAC
N_HYPOTHESES = 5  # hipóteses do RANSAC refinadas com ICP

ICP_SCALES = (0.04, 0.02, 0.01, 0.0075)  # distâncias máximas do ICP fino multi-escala
SELECT_SCALES = (0.06, 0.04)  # GICP rápido para escolher a hipótese (nuvens grosseiras)
FITNESS_DIST = 0.015  # distância usada para medir o fitness final
MIN_FITNESS = 0.28  # abaixo disto, o par é descartado (certos: > 0.32, errados: < 0.26)

USE_SKIP_PAIRS = False  # True = também regista (i, i+2); nestas cenas (45° entre câmaras) esses pares
# têm pouca sobreposição e são sempre descartados, só gastam tempo

# Extração da mesa e das caixas (versão 3)
PLANE_DIST = 0.02
VERTICAL_TOL = 0.1
VERTICAL_NORMAL_RADIUS = 0.03
TABLE_TOL = 0.02
CLUSTER_EPS = 0.03
CLUSTER_MIN = 10

SEED = 0


# ---------------------------------------------------------------------------
# Carregar e passar para o referencial de gravidade
# ---------------------------------------------------------------------------
def load_cloud(path, voxel):
    pc = o3d.io.read_point_cloud(str(path))
    if pc.is_empty():
        raise ValueError(f"Nuvem vazia ou ficheiro inválido: {path}")
    pc = pc.voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(
        nb_neighbors=OUTLIER_NB, std_ratio=OUTLIER_STD
    )
    return pc


def find_floor(pc):
    """Plano do chão (normal unitária a apontar para a câmara, d > 0).

    Procura o maior plano cuja normal aponta "para cima" na imagem (-y da câmara)
    e que tem uma boa parte dos pontos. Se o maior plano for uma parede,
    retira-o e tenta outra vez.
    """
    rest = pc
    for _ in range(5):
        plane, idx = rest.segment_plane(FLOOR_DIST, 3, 2000)
        n = np.asarray(plane[:3], float)
        d = float(plane[3])
        s = np.linalg.norm(n)
        n, d = n / s, d / s
        if d < 0:  # a câmara (origem) fica do lado positivo do plano
            n, d = -n, -d
        if n @ np.array([0.0, -1.0, 0.0]) > 0.5 and len(idx) > 0.1 * len(pc.points):
            return n, d
        rest = rest.select_by_index(idx, invert=True)
    raise RuntimeError("Não encontrei o chão")


def gravity_transform(pc):
    """T_g_c: leva pontos da câmara para um referencial com z = vertical,
    chão em z = 0 e a câmara por cima da origem."""
    up, d = find_floor(pc)
    x = np.array([0.0, 0.0, 1.0])  # eixo ótico projetado no plano horizontal
    x = x - (x @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, up])
    T[:3, 3] = [0.0, 0.0, d]
    return T


def prepare(path):
    pc = load_cloud(path, FINE_VOXEL)
    T_g_c = gravity_transform(pc)
    cam = T_g_c[:3, 3]
    pc.transform(T_g_c)

    z = np.asarray(pc.points)[:, 2]
    obj = pc.select_by_index(np.flatnonzero(z > ABOVE_FLOOR))
    obj.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=FINE_VOXEL * 3, max_nn=30)
    )
    obj.orient_normals_towards_camera_location(cam)
    dist = np.linalg.norm(np.asarray(obj.points) - cam, axis=1)
    near = obj.select_by_index(np.flatnonzero(dist < MAX_RANGE))

    coarse = obj.voxel_down_sample(COARSE_VOXEL)
    coarse.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=FPFH_NORMAL_RADIUS, max_nn=30)
    )
    coarse.orient_normals_towards_camera_location(cam)
    fpfh = reg.compute_fpfh_feature(
        coarse, o3d.geometry.KDTreeSearchParamHybrid(radius=FPFH_RADIUS, max_nn=150)
    )
    return dict(
        T_g_c=T_g_c, obj=obj, near=near, coarse=coarse, fpfh=np.asarray(fpfh.data).T
    )


# ---------------------------------------------------------------------------
# Registo de um par (no referencial de gravidade de cada nuvem)
# ---------------------------------------------------------------------------
def match_fpfh(f_src, f_tgt, ratio=0.9):
    """Correspondências fonte -> alvo que são mútuas ou passam o ratio test."""
    d, j = cKDTree(f_tgt).query(f_src, k=2)
    _, j_back = cKDTree(f_src).query(f_tgt, k=1)
    i = np.arange(len(f_src))
    keep = (j_back[j[:, 0]] == i) | (d[:, 0] < ratio * d[:, 1])
    return i[keep], j[keep, 0]


def yaw_matrix(theta, t):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def ransac_4dof(P, Q, rng):
    """RANSAC com 4 graus de liberdade (yaw + translação), P -> Q.

    Cada hipótese usa 2 correspondências. Devolve as N_HYPOTHESES melhores
    hipóteses distintas, por ordem de número de inliers.
    """
    n = len(P)
    a = rng.integers(0, n, RANSAC_ITERS)
    b = rng.integers(0, n, RANSAC_ITERS)
    vp = P[b, :2] - P[a, :2]
    vq = Q[b, :2] - Q[a, :2]
    lp = np.linalg.norm(vp, axis=1)
    lq = np.linalg.norm(vq, axis=1)
    # O par tem de preservar distâncias horizontais e a diferença de alturas
    ok = (
        (lp > 0.1)
        & (np.abs(lp - lq) < RANSAC_DIST)
        & (np.abs((P[b, 2] - P[a, 2]) - (Q[b, 2] - Q[a, 2])) < RANSAC_DIST)
    )
    a, vp, vq = a[ok], vp[ok], vq[ok]
    if len(a) == 0:
        return []

    theta = np.arctan2(vq[:, 1], vq[:, 0]) - np.arctan2(vp[:, 1], vp[:, 0])
    c, s = np.cos(theta), np.sin(theta)
    pa, qa = P[a], Q[a]
    t = np.stack(
        [
            qa[:, 0] - (c * pa[:, 0] - s * pa[:, 1]),
            qa[:, 1] - (s * pa[:, 0] + c * pa[:, 1]),
            qa[:, 2] - pa[:, 2],
        ],
        axis=1,
    )

    # Inliers de cada hipótese (em blocos, para não gastar memória)
    count = np.zeros(len(a), int)
    th2 = RANSAC_DIST**2
    for k in range(0, len(a), 1000):
        sl = slice(k, k + 1000)
        dx = c[sl, None] * P[:, 0] - s[sl, None] * P[:, 1] + t[sl, 0, None] - Q[:, 0]
        dy = s[sl, None] * P[:, 0] + c[sl, None] * P[:, 1] + t[sl, 1, None] - Q[:, 1]
        dz = P[:, 2] + t[sl, 2, None] - Q[:, 2]
        count[sl] = (dx * dx + dy * dy + dz * dz < th2).sum(axis=1)

    # Melhores hipóteses distintas (> 10° ou > 20 cm entre si)
    hyps = []
    for o in np.argsort(-count):
        distinct = all(
            abs(np.angle(np.exp(1j * (theta[o] - h_th)))) > np.radians(10)
            or np.linalg.norm(t[o] - h_t) > 0.2
            for h_th, h_t, _ in hyps
        )
        if distinct:
            hyps.append((theta[o], t[o], count[o]))
        if len(hyps) >= N_HYPOTHESES:
            break
    return [(yaw_matrix(th, tt), cnt) for th, tt, cnt in hyps]


# GICP (ICP generalizado) multi-escala, nas nuvens grosseiras, para escolher a
# hipótese. Com limiares grandes (10 cm) o ICP normal chegava a fugir 30 cm.
def gicp(src, tgt, T, scales=SELECT_SCALES, iters=30):
    for dist in scales:
        T = reg.registration_generalized_icp(
            src,
            tgt,
            dist,
            T,
            reg.TransformationEstimationForGeneralizedICP(),
            reg.ICPConvergenceCriteria(max_iteration=iters),
        ).transformation
    return T


# ICP ponto-a-plano com kernel robusto (Tukey) multi-escala, nas nuvens finas.
# Nos testes com o ground truth foi o mais estável em todas as cenas: o GICP e o
# ICP colorido ficavam, em alguns pares, a 2-7 cm da solução mesmo começando nela.
def icp(src, tgt, T, scales=ICP_SCALES, iters=100):
    for dist in scales:
        T = reg.registration_icp(
            src,
            tgt,
            dist,
            T,
            reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=dist)),
            reg.ICPConvergenceCriteria(max_iteration=iters),
        ).transformation
    return T


def register_pair(S, D, rng):
    """Transformação (no referencial de gravidade) que leva S para D, e o fitness."""
    i_s, i_d = match_fpfh(S["fpfh"], D["fpfh"])
    P = np.asarray(S["coarse"].points)[i_s]
    Q = np.asarray(D["coarse"].points)[i_d]
    hyps = ransac_4dof(P, Q, rng)
    if not hyps:
        return None, 0.0

    # 1) GICP rápido de cada hipótese nas nuvens grosseiras.
    #    Hipóteses que convergem para a mesma solução contam só uma vez.
    candidates = []  # (T, fitness grosseiro)
    for T0, _ in hyps:
        T = gicp(S["coarse"], D["coarse"], T0)
        fit = reg.evaluate_registration(S["coarse"], D["coarse"], 0.03, T).fitness
        same = [
            k
            for k, (Tc, _) in enumerate(candidates)
            if pose_error(T, Tc)[0] < 2.0 and pose_error(T, Tc)[1] < 5.0
        ]
        if not same:
            candidates.append((T, fit))
        elif fit > candidates[same[0]][1]:
            candidates[same[0]] = (T, fit)

    # 2) As candidatas razoáveis são refinadas nas nuvens finas e fica a de maior
    #    fitness fino. O fitness grosseiro não chega para decidir: há soluções
    #    deslocadas ~1 m ao longo de uma parede que têm fitness grosseiro maior
    #    do que a correta, mas fitness fino claramente menor.
    best_coarse = max(fit for _, fit in candidates)
    best_T, best_fit = None, -1.0
    for T, fit in candidates:
        if fit < 0.6 * best_coarse:
            continue
        T = icp(S["near"], D["near"], T)
        # o fitness é medido na nuvem inteira (sem o chão): separa melhor os pares
        # certos (> 0.35) dos errados (< 0.25)
        fit = reg.evaluate_registration(S["obj"], D["obj"], FITNESS_DIST, T).fitness
        if fit > best_fit:
            best_T, best_fit = T, fit
    return best_T, best_fit


# ---------------------------------------------------------------------------
# Grafo de poses
# ---------------------------------------------------------------------------
def camera_transform(Ds, i, j, T_gravity):
    """Converte T (gravidade de j -> gravidade de i) para câmara j -> câmara i."""
    return np.linalg.inv(Ds[i]["T_g_c"]) @ T_gravity @ Ds[j]["T_g_c"]


def initial_poses(n, edges):
    """Poses iniciais (T_0_i) por uma árvore de máximo fitness (Prim)."""
    poses = {0: np.eye(4)}
    while len(poses) < n:
        best = None
        for (i, j), (T, fit) in edges.items():  # T leva j -> i
            if (i in poses) != (j in poses) and (best is None or fit > best[0]):
                best = (fit, i, j, T)
        if best is None:
            raise RuntimeError(
                "O grafo não está ligado: há nuvens sem nenhum par válido"
            )
        _, i, j, T = best
        if i in poses:
            poses[j] = poses[i] @ T
        else:
            poses[i] = poses[j] @ np.linalg.inv(T)
    return [poses[k] for k in range(n)]


def optimize_poses(Ds, edges):
    n = len(Ds)
    poses = initial_poses(n, edges)
    graph = reg.PoseGraph()
    for P in poses:
        graph.nodes.append(reg.PoseGraphNode(P))

    # Nuvens no referencial da câmara, para as matrizes de informação
    cams = [copy.deepcopy(D["near"]).transform(np.linalg.inv(D["T_g_c"])) for D in Ds]
    for (i, j), (T, fit) in edges.items():
        info = reg.get_information_matrix_from_point_clouds(
            cams[j], cams[i], FITNESS_DIST, T
        )
        uncertain = not (
            j == i + 1
        )  # pares vizinhos = odometria; resto = fecho de ciclo
        graph.edges.append(reg.PoseGraphEdge(j, i, T, info, uncertain=uncertain))

    option = reg.GlobalOptimizationOption(
        max_correspondence_distance=FITNESS_DIST,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    reg.global_optimization(
        graph,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    return [np.asarray(node.pose) for node in graph.nodes]


# ---------------------------------------------------------------------------
# Extração da mesa e das caixas (versão 3)
# ---------------------------------------------------------------------------
def extract_plane(cloud, distance_threshold=PLANE_DIST, num_iterations=1000):
    plane, idx = cloud.segment_plane(
        distance_threshold=distance_threshold, ransac_n=3, num_iterations=num_iterations
    )
    plane = np.asarray(plane) / np.linalg.norm(plane[:3])
    return np.asarray(idx), plane


def get_aligned_with_direction(cloud, direction, tol_radians=VERTICAL_TOL):
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VERTICAL_NORMAL_RADIUS, max_nn=30)
    )
    normals = np.asarray(cloud.normals)
    cos = np.abs(normals @ direction) / np.linalg.norm(normals, axis=1)
    theta = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.flatnonzero(theta < tol_radians)


def points_above_table(points, table_plane, floor_plane, tol=TABLE_TOL):
    up = floor_plane[:3]
    table_plane = table_plane * np.sign(table_plane[:3] @ up)
    above_sign = -np.sign(table_plane[3] - floor_plane[3])
    height = (points @ table_plane[:3] + table_plane[3]) * above_sign
    return np.flatnonzero(height > tol)


def seeded_cluster(seed, target, eps=CLUSTER_EPS, min_points=CLUSTER_MIN):
    combined = seed + target
    n_seed = len(seed.points)
    labels = np.asarray(combined.cluster_dbscan(eps=eps, min_points=min_points))
    seed_labels = labels[:n_seed]
    seed_labels = seed_labels[seed_labels >= 0]
    if len(seed_labels) == 0:
        raise RuntimeError("O DBSCAN não encontrou nenhum grupo na mesa")
    biggest = np.bincount(seed_labels).argmax()
    return combined.select_by_index(np.flatnonzero(labels == biggest))


def extract_table_and_boxes(pc):
    floor_idx, floor_plane = extract_plane(pc)
    no_floor = pc.select_by_index(floor_idx, invert=True)

    horiz_idx = get_aligned_with_direction(no_floor, floor_plane[:3])
    if len(horiz_idx) < 3:
        raise RuntimeError("Não há superfícies horizontais além do chão")
    horiz = no_floor.select_by_index(horiz_idx)

    table_sub_idx, table_plane = extract_plane(horiz)
    table_idx = horiz_idx[table_sub_idx]
    table = no_floor.select_by_index(table_idx)
    remaining = no_floor.select_by_index(table_idx, invert=True)

    above_idx = points_above_table(
        np.asarray(remaining.points), table_plane, floor_plane
    )
    above = remaining.select_by_index(above_idx)
    return seeded_cluster(table, above)


# ---------------------------------------------------------------------------
# Avaliação com o ground truth (se existir)
# ---------------------------------------------------------------------------
def pose_error(T, T_gt):
    D = np.linalg.inv(T_gt) @ T
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return ang, np.linalg.norm(D[:3, 3]) * 100


def load_ground_truth(scene):
    gt_path = scene / "ground_truth.json"
    if not gt_path.exists():
        return None
    return [
        np.array(c["T_camera0_camera"]) for c in json.load(open(gt_path))["cameras"]
    ]


def evaluate(scene, poses):
    gt = load_ground_truth(scene)
    if gt is None:
        return None
    errors = [pose_error(T, G) for T, G in zip(poses, gt)]
    for k, (a, t) in enumerate(errors):
        print(f"   câmara {k}: erro {a:.2f}° {t:.2f} cm")
    max_a = max(e[0] for e in errors)
    max_t = max(e[1] for e in errors)
    print(f"   erro máximo: {max_a:.2f}° {max_t:.2f} cm")
    return max_a, max_t


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def set_seed(seed):
    global SEED
    SEED = seed
    o3d.utility.random.seed(seed)


def process_scene(scene, show=True):
    t_start = time.perf_counter()
    files = sorted((scene / "point_clouds").glob("*.ply"))
    n = len(files)
    print(f"\n=== {scene.name}: {n} nuvens ===")
    if n < 2:
        raise RuntimeError("São precisas pelo menos 2 nuvens")

    # 1. Preparar: referencial de gravidade + descritores
    Ds = [prepare(f) for f in files]

    # 2. Registar os pares
    pairs = [(i, i + 1) for i in range(n - 1)]
    if n > 2:
        pairs.append((0, n - 1))  # fecho do ciclo
    if USE_SKIP_PAIRS and n > 4:
        pairs += [(i, (i + 2) % n) if i + 2 < n else ((i + 2) % n, i) for i in range(n)]
    pairs = sorted({(min(p), max(p)) for p in pairs})

    gt = load_ground_truth(scene)
    rng = np.random.default_rng(SEED)
    edges = {}
    for i, j in pairs:
        T_g, fit = register_pair(Ds[j], Ds[i], rng)
        ok = T_g is not None and fit >= MIN_FITNESS
        msg = f"   par {j} -> {i}: fitness {fit:.2f}"
        if T_g is not None and gt is not None:
            a, t = pose_error(
                camera_transform(Ds, i, j, T_g), np.linalg.inv(gt[i]) @ gt[j]
            )
            msg += f" | erro real {a:.2f}° {t:.1f} cm"
        print(msg + ("" if ok else "  (descartado)"))
        if ok:
            edges[(i, j)] = (camera_transform(Ds, i, j, T_g), fit)

    # 3. Otimização global
    poses = optimize_poses(Ds, edges)
    result = evaluate(scene, poses)

    # 4. Unir: mesa + caixas, e a cena completa
    merged = o3d.geometry.PointCloud()
    merged_scene = o3d.geometry.PointCloud()
    for f, T in zip(files, poses):
        pc = load_cloud(f, MERGE_VOXEL)
        merged_scene += copy.deepcopy(pc).transform(T)
        merged += extract_table_and_boxes(pc).transform(T)
    merged = merged.voxel_down_sample(MERGE_VOXEL)
    merged_scene = merged_scene.voxel_down_sample(MERGE_VOXEL)

    out = scene / "merged.ply"
    out_scene = scene / "merged_scene.ply"
    o3d.io.write_point_cloud(str(out), merged)
    o3d.io.write_point_cloud(str(out_scene), merged_scene)
    print(f"   guardado {out} ({len(merged.points)} pontos)")
    print(f"   guardado {out_scene} ({len(merged_scene.points)} pontos)")
    print(f"   tempo: {time.perf_counter() - t_start:.0f} s")

    if show:
        o3d.visualization.draw_geometries(
            [merged], window_name=f"{scene.name} - mesa e caixas"
        )
    return result


def main():
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    parser = argparse.ArgumentParser(description="União de nuvens de pontos")
    parser.add_argument(
        "path",
        nargs="?",
        default=str(SCENE_PATH),
        help="pasta de uma cena (ou pasta com cenas, com --all)",
    )
    parser.add_argument(
        "--all", action="store_true", help="processar todas as cenas da pasta"
    )
    parser.add_argument("--no-show", action="store_true", help="não abrir janelas")
    parser.add_argument("--seed", type=int, default=SEED, help="semente do RANSAC")
    args = parser.parse_args()
    set_seed(args.seed)

    path = Path(args.path)
    scenes = (
        sorted(p for p in path.iterdir() if (p / "point_clouds").is_dir())
        if args.all
        else [path]
    )

    summary = {}
    for scene in scenes:
        try:
            summary[scene.name] = process_scene(scene, show=not args.no_show)
        except Exception as e:
            print(f"   ERRO: {e}")
            summary[scene.name] = "erro"

    if len(scenes) > 1:
        print("\nResumo (erro máximo por cena):")
        for name, r in summary.items():
            print(
                f"   {name}: "
                + (f"{r[0]:.2f}° {r[1]:.2f} cm" if isinstance(r, tuple) else str(r))
            )


if __name__ == "__main__":
    main()
