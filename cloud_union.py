"""
União das nuvens de pontos de uma cena e extração das caixas (SAVI - Trabalho 1)

Uso a partir de outro ficheiro
------------------------------
    from cloud_union import unir_caixas

    nuvem_caixas, T = unir_caixas("Trabalho1-prof/simulator/scenes/new_scene_Exposure")

    nuvem_caixas   o3d.geometry.PointCloud só com as caixas (sem chão, mesa nem paredes),
                   com o brilho e o contraste corrigidos, no referencial da câmara 0
    T              array (n, 4, 4): T[i] = T_camera0_camera_i, com T[0] = identidade.
                   A posição da câmara i é T[i][:3, 3]. A câmara i é o i-ésimo ficheiro de
                   point_clouds por ordem do nome (000.ply -> 0, 001.ply -> 1, ...)

Opções: mostrar=True abre uma janela com a nuvem final das caixas;
pasta_saida="..." grava caixas.ply e transformacoes.json nessa pasta.

Uso pela linha de comandos
--------------------------
    python cloud_union.py [pasta_da_cena] [--saida PASTA] [--mostrar]

Passos
------
1. Preparar cada nuvem (em paralelo): referencial de gravidade (z vertical, chão em
   z = 0), normais, descritores FPFH, brilho e contraste médios (nuvem inteira).
2. Otimização da cor: um s e um b por nuvem (cor' = s * cor + b), com o `minimize`,
   iguala o brilho e o contraste entre vistas, com regularização ridge. A correção é
   aplicada às caixas no passo 5 (o registo só usa geometria).
3. Registar os pares vizinhos (e o fecho do ciclo), em paralelo, com RANSAC de 4 graus
   de liberdade + GICP + ICP ponto-a-plano. Se alguma nuvem ficar sem nenhum par
   válido, recuperam-se os melhores pares descartados que a liguem.
4. Otimização do grafo de poses (distribui o erro pelo ciclo todo).
5. Extração das caixas em cada vista (em paralelo): pontos mais de TABLE_TOL acima da
   mesa, mais os lados das caixas dentro dessa faixa (normal horizontal). União no
   referencial da câmara 0 e limpeza final.

O paralelo usa processos (multiprocessing, método "spawn"). As nuvens do Open3D não podem
ser enviadas entre processos, por isso passam como arrays de numpy. No Windows, o ficheiro
que chama unir_caixas tem de ter `if __name__ == "__main__":` (o main.py já tem), senão
cada processo novo volta a correr esse ficheiro.
Não há seed fixa: o RANSAC é aleatório, por isso duas execuções podem dar resultados
ligeiramente diferentes. O ground_truth.json não é usado: só são precisas as nuvens.
"""

import argparse
import copy
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.optimize import minimize
from scipy.spatial import cKDTree

reg = o3d.pipelines.registration

# --------------------------------------------------------------------------------------------
# Parâmetros
# --------------------------------------------------------------------------------------------
# Cena usada quando se corre o ficheiro sem indicar nenhuma (relativa a este ficheiro)
CENA_EXEMPLO = (
    Path(__file__).resolve().parent
    / "Trabalho1-prof"
    / "simulator"
    / "scenes"
    / "new_scene_Exposure"
)

# Carregar nuvens
OUTLIERS_NB = 20
OUTLIERS_STD = 2.0

# Chão
FLOOR_DIST = 0.02  # distância ao plano do chão para um ponto contar como chão, 2 cm

# Preparar nuvens
MERGE_VOXEL = 0.005  # 0.5 cm: nuvem final
FINE_VOXEL = 0.01  # 1 cm: ICP
COARSE_VOXEL = 0.03  # 3 cm: FPFH e RANSAC
ABOVE_FLOOR = (
    0.03  # pontos usados no registo: mais de 3 cm acima do chão (> FLOOR_DIST,
)
# senão sobra ruído do chão)
MAX_RANGE = 3.0  # ICP fino só com pontos a menos de 3 m da câmara
FPFH_NORMAL_RADIUS = COARSE_VOXEL * 2.5
FPFH_RADIUS = COARSE_VOXEL * 6

# Registo
RANSAC_ITERS = 20000
RANSAC_DIST = 0.05  # distância de inlier no RANSAC
N_HYPOTHESES = 5  # hipóteses do RANSAC refinadas
ICP_SCALES = (0.04, 0.02, 0.01, 0.0075)  # ICP fino multi-escala
SELECT_SCALES = (0.06, 0.04)  # GICP rápido (nuvens grosseiras)
FITNESS_DIST = 0.015  # distância usada para medir o fitness
MIN_FITNESS = 0.23  # abaixo disto o par é descartado (a não ser que
# seja preciso para ligar o grafo)

# Extração da mesa e das caixas
PLANE_DIST = 0.02
VERTICAL_TOL = 0.1
VERTICAL_NORMAL_RADIUS = 0.03
TABLE_TOL = 0.02  # caixas = pontos mais de 2 cm acima da mesa (mais os lados, abaixo)
CLUSTER_EPS = 0.03
CLUSTER_MIN = 10

# Lados das caixas dentro da faixa de TABLE_TOL junto à mesa
SIDE_NORMAL_RADIUS = 0.015  # raio das normais na faixa (calculadas sem o tampo da mesa)
SIDE_MAX_UP = 0.5  # |normal · vertical| < 0.5: normal a menos de 30° da horizontal
SIDE_DIST = 0.015  # distância horizontal máxima a um ponto de caixa já encontrado
SIDE_MIN_HEIGHT = -0.005  # aceita até 0,5 cm abaixo do plano da mesa (ruído)

# Paralelo (processos). None = número de núcleos, no máximo o número de nuvens
MAX_WORKERS = None

# Otimização da cor
RIDGE_LAMBDA = 0.01
CONTRAST_WEIGHT = 1.0


# --------------------------------------------------------------------------------------------
# Carregar nuvens, referencial de gravidade, brilho e contraste
# --------------------------------------------------------------------------------------------
def load_cloud(path, voxel):
    # função que carrega as nuvens e remove outliers
    point_cloud = o3d.io.read_point_cloud(str(path))
    if point_cloud.is_empty():
        raise ValueError(f"Nuvem vazia ou ficheiro inválido: {path}")
    point_cloud = point_cloud.voxel_down_sample(voxel)
    point_cloud, _ = point_cloud.remove_statistical_outlier(
        nb_neighbors=OUTLIERS_NB, std_ratio=OUTLIERS_STD
    )
    return point_cloud


def find_floor(pc):
    # função que procura o maior plano cuja normal aponta "para cima" na imagem.
    # se o maior plano for, por exemplo, uma parede, retira-o e tenta outra vez.
    # devolve o plano [nx, ny, nz, d] no referencial da câmara, com a normal para cima
    search_cloud = pc
    for _ in range(5):
        plane, idx = search_cloud.segment_plane(FLOOR_DIST, 3, 2000)
        n = np.asarray(plane[:3], float)
        d = float(plane[3])
        s = np.linalg.norm(n)
        n, d = n / s, d / s
        if d < 0:  # a câmara (origem) fica do lado positivo do plano
            n, d = -n, -d
        if n @ np.array([0.0, -1.0, 0.0]) > 0.5 and len(idx) > 0.1 * len(pc.points):
            return np.append(n, d)
        search_cloud = search_cloud.select_by_index(idx, invert=True)
    raise RuntimeError("Não encontrei o chão")


def gravity_transform(floor_plane):
    # função que leva os pontos da câmara para um referencial com z vertical, chão em z = 0 e a
    # câmara por cima da origem
    up, d = floor_plane[:3], floor_plane[3]
    x = np.array([0.0, 0.0, 1.0])  # eixo ótico projetado no plano horizontal
    x = x - (x @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, up])
    T[:3, 3] = [0.0, 0.0, d]
    return T


def scene_statistics(pc):
    # função que calcula o brilho médio e o contraste (desvio padrão) da nuvem de pontos
    # (canais R, G e B juntos, entre 0 e 1)
    if not pc.has_colors():
        raise ValueError("A nuvem não tem cores")
    colors = np.asarray(pc.colors)
    return colors.mean(), colors.std()


def prepare_cloud(path):
    # função que prepara as nuvens a serem unidas
    point_cloud = load_cloud(path, FINE_VOXEL)
    brightness, contrast = scene_statistics(point_cloud)  # nuvem inteira
    floor = find_floor(point_cloud)
    T_g_c = gravity_transform(floor)
    cam = T_g_c[:3, 3]
    point_cloud.transform(T_g_c)

    z = np.asarray(point_cloud.points)[:, 2]
    obj = point_cloud.select_by_index(np.flatnonzero(z > ABOVE_FLOOR))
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
        T_g_c=T_g_c,
        floor=floor,
        obj=obj,
        near=near,
        coarse=coarse,
        fpfh=np.asarray(fpfh.data).T,
        brightness=brightness,
        contrast=contrast,
    )


# --------------------------------------------------------------------------------------------
# Registo de um par (no referencial de gravidade de cada nuvem)
# --------------------------------------------------------------------------------------------
def match_fpfh(f_src, f_tgt, ratio=0.9):
    # correspondências fonte -> alvo que são mútuas ou passam o ratio test
    d, j = cKDTree(f_tgt).query(f_src, k=2)
    _, j_back = cKDTree(f_src).query(f_tgt, k=1)
    i = np.arange(len(f_src))
    keep = (j_back[j[:, 0]] == i) | (d[:, 0] < ratio * d[:, 1])
    return i[keep], j[keep, 0]


def yaw_matrix(theta, t):
    # matriz de rotação em torno do eixo z, com translação t
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def ransac_4dof(P, Q, rng):
    # RANSAC com 4 graus de liberdade (yaw + translação), P -> Q. Cada hipótese usa 2
    # correspondências. Devolve as N_HYPOTHESES melhores hipóteses distintas.
    n = len(P)
    if n < 2:
        return []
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


def gicp(src, tgt, T, scales=SELECT_SCALES, iters=30):
    # GICP multi-escala, nas nuvens grosseiras, para escolher a hipótese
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


def icp(src, tgt, T, scales=ICP_SCALES, iters=100):
    # ICP ponto-a-plano com kernel robusto (Tukey), multi-escala, nas nuvens finas.
    # Só geometria: o Colored ICP foi testado e aumentou o erro das poses (0,14 -> 0,44 cm
    # na new_scene_Exposure), porque as faces das caixas têm cor quase uniforme e ainda há
    # diferenças de cor entre vistas.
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


def pose_error(T, T_ref):
    # diferença de rotação (graus) e de translação (cm) entre duas transformações
    # (usada para juntar candidatas do registo que convergem para a mesma solução)
    D = np.linalg.inv(T_ref) @ T
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return ang, np.linalg.norm(D[:3, 3]) * 100


def register_pair(S, D, rng):
    # transformação (no referencial de gravidade) que leva S para D, e o fitness
    i_s, i_d = match_fpfh(S["fpfh"], D["fpfh"])
    P = np.asarray(S["coarse"].points)[i_s]
    Q = np.asarray(D["coarse"].points)[i_d]
    hyps = ransac_4dof(P, Q, rng)
    if not hyps:
        return None, 0.0

    # 1) GICP rápido de cada hipótese. As que convergem para a mesma solução contam uma vez.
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

    # 2) As candidatas razoáveis são refinadas nas nuvens finas e fica a de maior fitness
    best_coarse = max(fit for _, fit in candidates)
    best_T, best_fit = None, -1.0
    for T, fit in candidates:
        if fit < 0.6 * best_coarse:
            continue
        T = icp(S["near"], D["near"], T)
        fit = reg.evaluate_registration(S["obj"], D["obj"], FITNESS_DIST, T).fitness
        if fit > best_fit:
            best_T, best_fit = T, fit
    return best_T, best_fit


# --------------------------------------------------------------------------------------------
# Grafo de poses
# --------------------------------------------------------------------------------------------
def camera_transform(Ds, i, j, T_gravity):
    # converte T (gravidade de j -> gravidade de i) para câmara j -> câmara i
    return np.linalg.inv(Ds[i]["T_g_c"]) @ T_gravity @ Ds[j]["T_g_c"]


def connect_graph(n, edges, rejected):
    # Se alguma nuvem ficar sem ligação ao resto, recupera dos pares descartados os de
    # maior fitness que a liguem (só os necessários).
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        parent[find(i)] = find(j)
    for (i, j), (T, fit) in sorted(rejected.items(), key=lambda kv: -kv[1][1]):
        if find(i) != find(j):
            edges[(i, j)] = (T, fit)
            parent[find(i)] = find(j)
            print(
                f"   par {j} -> {i} recuperado (fitness {fit:.2f}) para ligar o grafo"
            )
    return edges


def initial_poses(n, edges):
    # poses iniciais (T_0_i) por uma árvore de máximo fitness (Prim)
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
    # otimização global do grafo de poses; a câmara 0 fica fixa (identidade)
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
    reg.global_optimization(
        graph,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    return np.array([np.asarray(node.pose) for node in graph.nodes])


# --------------------------------------------------------------------------------------------
# Extração das caixas (em cada vista, no referencial da câmara)
# --------------------------------------------------------------------------------------------
def extract_plane(cloud, distance_threshold=PLANE_DIST, num_iterations=1000):
    plane, idx = cloud.segment_plane(
        distance_threshold=distance_threshold, ransac_n=3, num_iterations=num_iterations
    )
    plane = np.asarray(plane) / np.linalg.norm(plane[:3])
    return np.asarray(idx), plane


def get_aligned_with_direction(cloud, direction, tol_radians=VERTICAL_TOL):
    # índices dos pontos cuja normal está alinhada com `direction`
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VERTICAL_NORMAL_RADIUS, max_nn=30)
    )
    normals = np.asarray(cloud.normals)
    cos = np.abs(normals @ direction) / np.linalg.norm(normals, axis=1)
    theta = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.flatnonzero(theta < tol_radians)


def height_above_table(points, table_plane, floor_plane):
    # altura (m) de cada ponto acima do plano da mesa; o "cima" vem da normal do chão
    up = floor_plane[:3]
    table_plane = table_plane * np.sign(table_plane[:3] @ up)
    above_sign = -np.sign(table_plane[3] - floor_plane[3])
    return (points @ table_plane[:3] + table_plane[3]) * above_sign


def points_above_table(points, table_plane, floor_plane, tol=TABLE_TOL):
    # índices dos pontos acima do plano da mesa (mais de `tol`)
    return np.flatnonzero(height_above_table(points, table_plane, floor_plane) > tol)


def seeded_cluster(seed, target, eps=CLUSTER_EPS, min_points=CLUSTER_MIN):
    # grupo (DBSCAN) ligado à semente (a mesa). Devolve só os pontos que vêm de `target`
    # (as caixas), sem os pontos da mesa. Paredes e móveis que não tocam na mesa ficam de fora.
    combined = seed + target
    n_seed = len(seed.points)
    labels = np.asarray(combined.cluster_dbscan(eps=eps, min_points=min_points))
    seed_labels = labels[:n_seed]
    seed_labels = seed_labels[seed_labels >= 0]
    if len(seed_labels) == 0:
        raise RuntimeError("O DBSCAN não encontrou nenhum grupo na mesa")
    biggest = np.bincount(seed_labels).argmax()
    idx = np.flatnonzero(labels == biggest)
    idx = idx[idx >= n_seed]
    return combined.select_by_index(idx)


def extract_boxes(pc, floor_plane):
    # caixas de uma vista. O chão já é conhecido (find_floor), por isso não se volta a
    # procurar com RANSAC: assim uma parede grande nunca é confundida com o chão.
    pts = np.asarray(pc.points)
    floor_idx = np.flatnonzero(
        np.abs(pts @ floor_plane[:3] + floor_plane[3]) < PLANE_DIST
    )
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
    boxes = seeded_cluster(table, above)
    return add_box_sides(boxes, remaining, table_plane, floor_plane)


def add_box_sides(boxes, remaining, table_plane, floor_plane):
    # Recupera os lados das caixas que ficaram na faixa de TABLE_TOL junto à mesa: pontos
    # dessa faixa com normal horizontal (paredes laterais) e que estão, na horizontal, a
    # menos de SIDE_DIST de um ponto de caixa já encontrado (assim a borda da mesa e outros
    # objetos ficam de fora).
    if boxes.is_empty():
        return boxes
    up = floor_plane[:3]
    h = height_above_table(np.asarray(remaining.points), table_plane, floor_plane)
    band = remaining.select_by_index(
        np.flatnonzero((h > SIDE_MIN_HEIGHT) & (h <= TABLE_TOL))
    )
    if band.is_empty():
        return boxes

    # normais com raio pequeno, só com a faixa e as caixas (sem o tampo da mesa), para os
    # lados não ficarem com a normal inclinada pela mesa
    n_band = len(band.points)
    combined = band + boxes
    combined.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=SIDE_NORMAL_RADIUS, max_nn=30)
    )
    side = np.abs(np.asarray(combined.normals)[:n_band] @ up) < SIDE_MAX_UP
    side_idx = np.flatnonzero(side)
    if len(side_idx) == 0:
        return boxes

    # distância horizontal (projeção no plano da mesa) ao ponto de caixa mais próximo
    def horizontal(p):
        return p - np.outer(p @ up, up)

    tree = cKDTree(horizontal(np.asarray(boxes.points)))
    dist, _ = tree.query(horizontal(np.asarray(band.points)[side_idx]), k=1)
    keep = side_idx[dist < SIDE_DIST]
    return boxes + band.select_by_index(keep)


# --------------------------------------------------------------------------------------------
# Otimização da cor (brilho e contraste)
# --------------------------------------------------------------------------------------------
def objective_function(
    params, brightness, contrast, target, contrast_weight, ridge_lambda
):
    # função que computa o erro para a otimização
    n = len(brightness)

    # Define os parâmetros: [s_0 ... s_n-1, b_0 ... b_n-1]
    s = params[:n]
    b = params[n:]

    # brilho de cada nuvem igual ao alvo (média do brilho de todas)
    corrected_brightness = s * brightness + b
    errors_brightness = target - corrected_brightness

    # contraste igual em todas as nuvens (cor' = s * cor + b multiplica o desvio padrão por |s|)
    corrected_contrast = np.abs(s) * contrast
    contrast_term = contrast_weight * np.sum(
        (corrected_contrast - corrected_contrast.mean()) ** 2
    )

    ridge = ridge_lambda * (np.sum((s - 1) ** 2) + np.sum(b**2))
    return np.sum(errors_brightness**2) + contrast_term + ridge


def optimize_colors(brightness, contrast):
    # devolve s e b de cada nuvem
    n = len(brightness)
    x0 = np.concatenate([np.ones(n), np.zeros(n)])  # palpite inicial: s = 1, b = 0
    res = minimize(
        objective_function,
        x0,
        args=(brightness, contrast, brightness.mean(), CONTRAST_WEIGHT, RIDGE_LAMBDA),
        method="L-BFGS-B",
    )
    return res.x[:n], res.x[n:]


def correct_colors(pc, s, b):
    # devolve uma cópia da nuvem com as cores corrigidas: cor' = s * cor + b
    out = copy.deepcopy(pc)
    colors = np.asarray(out.colors)
    out.colors = o3d.utility.Vector3dVector(np.clip(s * colors + b, 0, 1))
    return out


# --------------------------------------------------------------------------------------------
# Paralelo com multiprocessing
# As nuvens do Open3D não são "picklable" (não podem ser enviadas para outro processo), por
# isso vão e voltam como arrays de numpy e são reconstruídas do outro lado. As funções que
# correm nos processos têm de estar ao nível do módulo, para o "spawn" as encontrar.
# --------------------------------------------------------------------------------------------
CLOUD_KEYS = ("obj", "near", "coarse")  # nuvens dentro do dicionário de prepare_cloud


def cloud_to_arrays(pc):
    data = {"points": np.asarray(pc.points).copy()}
    if pc.has_colors():
        data["colors"] = np.asarray(pc.colors).copy()
    if pc.has_normals():
        data["normals"] = np.asarray(pc.normals).copy()
    return data


def arrays_to_cloud(data):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(data["points"])
    if "colors" in data:
        pc.colors = o3d.utility.Vector3dVector(data["colors"])
    if "normals" in data:
        pc.normals = o3d.utility.Vector3dVector(data["normals"])
    return pc


def pack_cloud_data(D):
    # dicionário de prepare_cloud -> só numpy (para enviar entre processos)
    return {k: cloud_to_arrays(v) if k in CLOUD_KEYS else v for k, v in D.items()}


def unpack_cloud_data(D):
    # o inverso de pack_cloud_data
    return {k: arrays_to_cloud(v) if k in CLOUD_KEYS else v for k, v in D.items()}


def init_worker(verbosity):
    # cada processo novo fica com o mesmo nível de mensagens do Open3D que o principal
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel(verbosity))


def prepare_worker(path):
    return pack_cloud_data(prepare_cloud(path))


def register_worker(S, D):
    # cada processo tem o seu gerador aleatório (sem seed fixa)
    return register_pair(
        unpack_cloud_data(S), unpack_cloud_data(D), np.random.default_rng()
    )


def boxes_worker(path, floor, s, b, T):
    # caixas de uma vista, com a cor corrigida, já no referencial da câmara 0
    boxes = extract_boxes(load_cloud(path, MERGE_VOXEL), floor)
    return cloud_to_arrays(correct_colors(boxes, s, b).transform(T))


# --------------------------------------------------------------------------------------------
# Função principal
# --------------------------------------------------------------------------------------------
def unir_caixas(caminho_cena, mostrar=False, pasta_saida=None):
    """
    Une as nuvens de uma cena e devolve (nuvem_caixas, transformacoes).

    caminho_cena   pasta da cena, com a subpasta point_clouds (*.ply)
    mostrar        True abre uma janela com a nuvem final das caixas
    pasta_saida    se for dada, grava lá caixas.ply e transformacoes.json (sobrepõe)

    nuvem_caixas   o3d.geometry.PointCloud só com as caixas, cor corrigida, referencial da
                   câmara 0
    transformacoes array (n, 4, 4) com T_camera0_camera_i; transformacoes[0] = identidade
    """
    t_start = time.perf_counter()
    scene = Path(caminho_cena)
    files = sorted((scene / "point_clouds").glob("*.ply"))
    n = len(files)
    print(f"\n=== {scene.name}: {n} nuvens ===")
    if n < 2:
        raise RuntimeError(
            f"São precisas pelo menos 2 nuvens em {scene / 'point_clouds'}"
        )

    # Um só conjunto de processos para os passos 1, 3 e 5 (arrancar processos custa tempo)
    workers = MAX_WORKERS or min(n, os.cpu_count() or 1)
    print(f"   {workers} processos em paralelo")
    ctx = multiprocessing.get_context("spawn")
    verbosity = int(o3d.utility.get_verbosity_level())
    # Cada processo do Open3D também usa vários threads (OpenMP). Os núcleos são divididos
    # pelos processos para não competirem entre si. A variável só é lida quando cada
    # processo novo arranca; o processo principal não é afetado.
    old_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // workers))
    try:
        pool = ctx.Pool(workers, initializer=init_worker, initargs=(verbosity,))
    finally:
        if old_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old_omp
    with pool:
        boxes_after, poses = _pipeline(pool, files, n)
    return _finish(scene, files, boxes_after, poses, mostrar, pasta_saida, t_start)


def _pipeline(pool, files, n):
    # passos 1 a 5; o que é independente vai para os processos do `pool`

    # 1. Preparar (em paralelo): referencial de gravidade + descritores + brilho e contraste
    packed = pool.map(prepare_worker, files)
    clouds = [unpack_cloud_data(p) for p in packed]

    # 2. Otimizar o brilho e o contraste das nuvens, antes do registo
    brightness = np.array([c["brightness"] for c in clouds])
    contrast = np.array([c["contrast"] for c in clouds])
    s, b = optimize_colors(brightness, contrast)
    print("   brilho antes:    ", np.round(brightness, 3))
    print("   brilho depois:   ", np.round(s * brightness + b, 3))
    print("   contraste antes: ", np.round(contrast, 3))
    print("   contraste depois:", np.round(np.abs(s) * contrast, 3))
    print("   s:", np.round(s, 3))
    print("   b:", np.round(b, 3))
    # s e b são aplicados às caixas no passo 5. O registo só usa geometria.

    # 3. Registar os pares vizinhos e o fecho do ciclo (em paralelo)
    pairs = [(i, i + 1) for i in range(n - 1)]
    if n > 2:
        pairs.append((0, n - 1))
    pairs = sorted({(min(p), max(p)) for p in pairs})

    # T_g leva a nuvem j para a nuvem i
    registered = pool.starmap(
        register_worker, [(packed[j], packed[i]) for i, j in pairs]
    )

    edges, rejected = {}, {}
    for (i, j), (T_g, fit) in zip(pairs, registered):
        msg = f"   par {j} -> {i}: fitness {fit:.2f}"
        if T_g is None:
            print(msg + "  (sem solução)")
            continue
        T = camera_transform(clouds, i, j, T_g)
        if fit >= MIN_FITNESS:
            edges[(i, j)] = (T, fit)
            print(msg)
        else:
            rejected[(i, j)] = (T, fit)
            print(msg + "  (descartado)")
    edges = connect_graph(n, edges, rejected)

    # 4. Otimização global das poses (T_camera0_camera_i)
    poses = optimize_poses(clouds, edges)

    # 5. Extrair as caixas de cada vista (em paralelo) e unir no referencial da câmara 0
    views = pool.starmap(
        boxes_worker,
        [(files[i], clouds[i]["floor"], s[i], b[i], poses[i]) for i in range(n)],
    )
    boxes_after = o3d.geometry.PointCloud()
    for view in views:
        boxes_after += arrays_to_cloud(view)
    return boxes_after, poses


def _finish(scene, files, boxes_after, poses, mostrar, pasta_saida, t_start):
    # limpeza final: junta os pontos repetidos e tira pontos soltos
    boxes_after = boxes_after.voxel_down_sample(MERGE_VOXEL)
    boxes_after, _ = boxes_after.remove_statistical_outlier(
        nb_neighbors=OUTLIERS_NB, std_ratio=OUTLIERS_STD
    )
    print(f"   caixas: {len(boxes_after.points)} pontos")

    if pasta_saida is not None:
        out_dir = Path(pasta_saida)
        out_dir.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(out_dir / "caixas.ply"), boxes_after)
        with open(out_dir / "transformacoes.json", "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "T_camera0_camera": {
                        f.stem: T.tolist() for f, T in zip(files, poses)
                    }
                },
                fp,
                indent=2,
            )
        print(
            f"   guardado {out_dir / 'caixas.ply'} e {out_dir / 'transformacoes.json'}"
        )
    print(f"   tempo: {time.perf_counter() - t_start:.0f} s")

    # 6. Mostrar a nuvem final das caixas
    if mostrar:
        o3d.visualization.draw_geometries(
            [boxes_after],
            window_name=f"{scene.name}: caixas",
            lookat=boxes_after.get_center(),
            front=[0.0, -0.3, -1.0],
            up=[0.0, -1.0, 0.0],
            zoom=0.5,
        )

    return boxes_after, poses


def main():
    parser = argparse.ArgumentParser(
        description="Une as nuvens de uma cena e extrai as caixas (referencial da câmara 0)."
    )
    parser.add_argument(
        "cena",
        nargs="?",
        default=CENA_EXEMPLO,
        help="pasta da cena (com point_clouds/); por omissão new_scene_Exposure",
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="pasta onde gravar caixas.ply e transformacoes.json",
    )
    parser.add_argument(
        "--mostrar", action="store_true", help="abre a janela de visualização"
    )
    args = parser.parse_args()

    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    unir_caixas(args.cena, mostrar=args.mostrar, pasta_saida=args.saida)


if __name__ == "__main__":
    main()
