import math
import numpy as np
from calculate_search import calculate_cost
from collections import defaultdict

def euclidean_cost(a, b):
    ax, ay, az = a; bx, by, bz = b
    dx, dy, dz = (ax - bx), (ay - by), (az - bz)
    return math.sqrt(dx*dx + dy*dy + dz*dz)

def segment_aabb_intersect(p, q, bmin, bmax, eps=1e-9, inclusive=False):
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    d = q - p
    bmin_ = np.asarray(bmin, dtype=float) + eps
    bmax_ = np.asarray(bmax, dtype=float) - eps
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < eps:
            if p[i] < bmin_[i] or p[i] > bmax_[i]:
                return False
            continue
        inv = 1.0 / d[i]
        t_enter = (bmin_[i] - p[i]) * inv
        t_exit  = (bmax_[i] - p[i]) * inv
        if t_enter > t_exit: t_enter, t_exit = t_exit, t_enter
        if t_enter > t0: t0 = t_enter
        if t_exit  < t1: t1 = t_exit
        if inclusive:
            if t0 > t1: return False
        else:
            if t0 >= t1: return False
    return (t0 < 1.0) and (t1 > 0.0) if not inclusive else (t0 <= 1.0 and t1 >= 0.0)

def segment_intersects_any_aabb(p, q, obstacles, eps=1e-9):
    P = np.array(p, dtype=float); Q = np.array(q, dtype=float)
    seg_min = np.minimum(P, Q); seg_max = np.maximum(P, Q)
    for (xmin, ymin, zmin, xmax, ymax, zmax) in obstacles:
        if (seg_max[0] < xmin or seg_min[0] > xmax or
            seg_max[1] < ymin or seg_min[1] > ymax or
            seg_max[2] < zmin or seg_min[2] > zmax):
            continue
        bmin = np.array([xmin, ymin, zmin], dtype=float)
        bmax = np.array([xmax, ymax, zmax], dtype=float)
        if segment_aabb_intersect(P, Q, bmin, bmax, eps=eps, inclusive=False):
            return True
    return False

def define_cut_planes(obstacles, start, goal, num_layers=5):
    if not obstacles:
        return sorted(list({start[2], goal[2]}))
    z_samples = []
    for (_, _, zmin, _, _, zmax) in obstacles:
        z_samples.append(zmin); z_samples.append(zmax)
    z_arr = np.array(z_samples, dtype=float)
    qs = np.linspace(0.2, 1.0, num_layers)
    layers = list(np.quantile(z_arr, qs))
    layers += [float(start[2]), float(goal[2])]
    return sorted(set([round(z, 6) for z in layers]))

def obstacle_intersects_layer(obs6, z, eps=1e-9):
    return (obs6[2] - eps) <= z <= (obs6[5] + eps)

def corners_on_layer(obs6, z):
    xmin, ymin, _, xmax, ymax, _ = obs6
    return np.array([
        [xmin, ymin, z],
        [xmax, ymin, z],
        [xmax, ymax, z],
        [xmin, ymax, z],
    ], dtype=float)

def angular_extreme_indices(node_xy, corners_xy):
    v = corners_xy - node_xy[None, :]
    ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    return int(np.argmin(ang)), int(np.argmax(ang))

def candidate_targets_for_node(v, z_targets, obstacles, nodes_set, node_owner):
    """
    生成 v 的候选：对目标层的每个障碍，仅取“极小角/极大角”两个角点。
    关键：若该障碍就是 v 的所属障碍，直接跳过（避免贴面边）。
    """
    vx, vy, _ = v
    v_xy = np.array([vx, vy], dtype=float)
    owner_v = node_owner.get(v, None)

    cands = []
    for z2 in z_targets:
        for oi, obs in enumerate(obstacles):
            if not obstacle_intersects_layer(obs, z2):
                continue
            # 跳过“同一障碍”
            if owner_v is not None and owner_v == oi:
                continue
            cnr = corners_on_layer(obs, z2)       # (4,3)
            i_min, i_max = angular_extreme_indices(v_xy, cnr[:, :2])
            for idx in (i_min, i_max):
                u = tuple(cnr[idx])
                if u == v: 
                    continue
                if u in nodes_set:
                    cands.append(u)
    # 去重
    return list(dict.fromkeys(cands))

def build_evg_graph(
    obstacles,
    start,
    goal,
    *,
    num_layers=5,
    connect_neighbor_layers=True,
    cost_fn=calculate_cost
):
    if cost_fn is None:
        cost_fn = euclidean_cost

    # 1) 切层
    layers = define_cut_planes(obstacles, start, goal, num_layers=num_layers)
    layer_index = {z: i for i, z in enumerate(layers)}

    # 2) 节点 + 所属障碍映射（关键改动点）
    nodes = set()
    node_owner = dict()   # node(tuple) -> obs_idx or None
    s = tuple(start); g = tuple(goal)
    nodes.add(s); nodes.add(g)
    node_owner[s] = None; node_owner[g] = None

    for oi, obs in enumerate(obstacles):
        for z in layers:
            if not obstacle_intersects_layer(obs, z):
                continue
            for p in corners_on_layer(obs, z):
                tp = tuple(p.tolist())
                nodes.add(tp)
                # 若已有，不覆盖，默认一个节点属于添加它的第一个障碍（AABB 不重叠假设）
                node_owner.setdefault(tp, oi)

    nodes_set = set(nodes)

    # 分层分组
    nodes_by_layer = defaultdict(list)
    for n in nodes:
        z_sel = min(layers, key=lambda zz: abs(zz - n[2]))
        nodes_by_layer[z_sel].append(n)

    # 3) 生成边
    edges = {n: [] for n in nodes}
    def add_undirected(a, b, w):
        if all(x[0] != b for x in edges[a]):
            edges[a].append((b, w))
        if all(x[0] != a for x in edges[b]):
            edges[b].append((a, w))

    # 3.1 S↔G 直连特判
    if not segment_intersects_any_aabb(start, goal, obstacles):
        w = cost_fn(start, goal)
        add_undirected(s, g, w)

    # 3.2 同层 + 相邻层的极角候选
    for z in layers:
        layer_nodes = nodes_by_layer.get(z, [])
        if not layer_nodes:
            continue
        neighbor_zs = []
        if connect_neighbor_layers:
            idx = layer_index[z]
            if idx - 1 >= 0: neighbor_zs.append(layers[idx - 1])
            if idx + 1 < len(layers): neighbor_zs.append(layers[idx + 1])
        z_targets = [z] + neighbor_zs

        for v in layer_nodes:
            cand_us = candidate_targets_for_node(v, z_targets, obstacles, nodes_set, node_owner)
            for u in cand_us:
                # 二次保险：同障碍直接跳过（无论同层/跨层）
                if (node_owner.get(v, None) is not None) and (node_owner.get(v, None) == node_owner.get(u, None)):
                    continue
                if segment_intersects_any_aabb(v, u, obstacles):
                    continue
                w = cost_fn(v, u)
                add_undirected(v, u, w)

    return nodes, edges
