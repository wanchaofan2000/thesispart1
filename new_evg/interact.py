'''
    本文件实现了判断线段与长方体是否相交的函数line_intersects_box
'''
import numpy as np
from shapely.geometry import LineString, Polygon

def get_obstacle_xy_polygon(obstacle):
    x_min, y_min, _, x_max, y_max, _ = obstacle
    vertices = [
        (x_min, y_min), 
        (x_min, y_max), 
        (x_max, y_min), 
        (x_max, y_max)
    ]
    return Polygon(vertices)

def line_intersects_2d(start, goal, obstacles):
    # 计算线段的 xy 投影
    line = LineString([(start[0], start[1]), (goal[0], goal[1])])
    intersecting_projections = []
    
    for obstacle in obstacles:
        # 获取障碍物的 xy 投影多边形
        obstacle_polygon = get_obstacle_xy_polygon(obstacle)
        
        # 判断线段是否与多边形相交
        if line.intersects(obstacle_polygon):
            intersecting_projections.append(obstacle_polygon)
    
    return intersecting_projections


def line_intersects_box(p1, p2, obstacles):
    """
    判断线段是否与任何障碍物（长方体）相交。
    
    参数:
        p1: tuple，线段起点 (x1, y1, z1)
        p2: tuple，线段终点 (x2, y2, z2)
        obstacles: list of tuples，每个障碍物由 (xmin, ymin, zmin, xmax, ymax, zmax) 表示
        
    返回:
        bool: 如果线段与任一障碍物相交，返回 True；否则返回 False。
    """
    P1, P2 = np.array(p1), np.array(p2)
    d = P2 - P1  # 线段方向向量

    box_normals = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1])
    ]

    # 构造分离轴集合
    axes = [d] + box_normals + [np.cross(d, n) for n in box_normals if np.linalg.norm(np.cross(d, n)) > 1e-6]

    for obstacle in obstacles:
        box_min = np.array(obstacle[:3]) + 1e-6  # 收缩边界，避免与边界相交
        box_max = np.array(obstacle[3:6]) - 1e-6
        box_vertices = get_box_vertices(box_min, box_max)

        # 逐轴检测投影是否重叠
        if all(projection_overlaps(P1, P2, box_vertices, axis) for axis in axes):
            # 如果所有分离轴的投影重叠，表示穿过了长方体
            return True

    return False

def get_box_vertices(box_min, box_max):
    """
    计算长方体的8个顶点。
    """
    box_vertices = [
        [box_min[0], box_min[1], box_min[2]],
        [box_min[0], box_min[1], box_max[2]],
        [box_min[0], box_max[1], box_min[2]],
        [box_min[0], box_max[1], box_max[2]],
        [box_max[0], box_min[1], box_min[2]],
        [box_max[0], box_min[1], box_max[2]],
        [box_max[0], box_max[1], box_min[2]],
        [box_max[0], box_max[1], box_max[2]]
    ]
    return np.array(box_vertices)

def projection_overlaps(P1, P2, box_vertices, axis):
    """
    检查线段和长方体在某个轴上的投影是否重叠。
    """
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:  # 避免零向量
        return True

    axis = axis / axis_norm

    # 计算线段的投影范围
    line_proj = [np.dot(P1, axis), np.dot(P2, axis)]
    # 计算长方体的投影范围
    box_proj = [np.dot(vertex, axis) for vertex in box_vertices]

    line_min, line_max = min(line_proj), max(line_proj)
    box_min, box_max = min(box_proj), max(box_proj)

    # 检查投影是否重叠，并确保线段不止交于边界点
    if line_max < box_min or box_max < line_min:
        return False  # 投影不重叠，返回 False

    # 如果投影重叠，还需确保线段与长方体的交点不是单点相交
    return not (line_min == box_min or line_max == box_max)


from shapely.geometry import Polygon, LineString, Point
from shapely.prepared import prep
import numpy as np
import math

def obstacle_intersects_layer(obs, z, eps=1e-9):
    return (obs['zmin'] - eps) <= z <= (obs['zmax'] + eps)

def layer_rect_polygon(obs):
    # 障碍在 xy 平面的投影矩形（按 AABB 直接构造四点）
    xmin, ymin, xmax, ymax = obs['xmin'], obs['ymin'], obs['xmax'], obs['ymax']
    return Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])

def layer_corners_for_obs(obs, z):
    # 该层上的四个角点（三维）：把四个 xy 角点的 z 替换成该层 z
    xmin, ymin, xmax, ymax = obs['xmin'], obs['ymin'], obs['xmax'], obs['ymax']
    return np.array([
        [xmin, ymin, z],
        [xmax, ymin, z],
        [xmax, ymax, z],
        [xmin, ymax, z],
    ], dtype=float)

def prepare_layer_cache(obstacles, layers, eps=1e-9):
    """
    返回：
    - layer_polys[z] = [(obs_idx, poly, poly_neg, prepped, prepped_neg), ...]
    - layer_corners[z] = {obs_idx: np.ndarray shape(4,3)}
    - obs_aabb_list = [(bmin(np.array3), bmax(np.array3))]  # 留给3D检测用
    """
    layer_polys = {}
    layer_corners = {}
    for z in layers:
        lst = []
        cnr = {}
        for oi, obs in enumerate(obstacles):
            if not obstacle_intersects_layer(obs, z, eps): 
                continue
            poly = layer_rect_polygon(obs)
            # 负 buffer 缩小一丝，降低擦边假相交
            poly_neg = poly.buffer(-1e-9)
            lst.append((oi, poly, poly_neg, prep(poly), prep(poly_neg)))
            cnr[oi] = layer_corners_for_obs(obs, z)
        layer_polys[z] = lst
        layer_corners[z] = cnr
    # 3D 盒子（给 slab/line_intersects_box 用）
    obs_aabb_list = []
    for obs in obstacles:
        bmin = np.array([obs['xmin'], obs['ymin'], obs['zmin']], dtype=float)
        bmax = np.array([obs['xmax'], obs['ymax'], obs['zmax']], dtype=float)
        obs_aabb_list.append((bmin, bmax))
    return layer_polys, layer_corners, obs_aabb_list

# ======== B1: 从一个节点看每个障碍只取“两端极角顶点” ========

def _unwrap_angles(angles):
    """把 [-pi,pi] 的角序列按照相邻差值展开成单调序列，便于求角域端点。"""
    a = np.asarray(angles, dtype=float)
    a = np.unwrap(a)  # 利用 numpy 自动处理跨 -pi/pi 的跳变
    return a

def turning_points_for_node(node_xy, obstacle_corners_xy):
    """
    给定一个节点的 xy 和某个障碍在同一层的四个 xy 角点：
    返回这个障碍相对于该节点的“两端极角顶点”下标（最多2个，可能重复需要去重）。
    """
    # 向量与角度
    vecs = obstacle_corners_xy - node_xy[None, :]  # (4,2)
    angles = np.arctan2(vecs[:,1], vecs[:,0])      # (4,)
    # 展开角度避免跨界
    a = _unwrap_angles(angles)
    # 在展开后的角域上，找最小与最大角对应的两个点
    i_min = int(np.argmin(a))
    i_max = int(np.argmax(a))
    return [i_min, i_max]

def candidates_by_angular_extremes(node_xyz, z, layer_corners_z, exclude_obs_idx=None):
    """
    对该层所有障碍，取“两端极角顶点”作为候选。
    - node_xyz: (3,)
    - z: 当前层
    - layer_corners_z: {obs_idx: (4,3)}
    - exclude_obs_idx: 可选，跳过和该节点属于同一障碍的情况
    返回：[(candidate_xyz(np.array3), obs_idx, corner_local_index), ...]
    """
    node_xy = np.array([node_xyz[0], node_xyz[1]], dtype=float)
    cands = []
    for oi, cnr3 in layer_corners_z.items():
        if exclude_obs_idx is not None and oi == exclude_obs_idx:
            continue
        cnr2 = cnr3[:, :2]  # (4,2)
        idxs = turning_points_for_node(node_xy, cnr2)
        for k in idxs:
            cands.append((cnr3[k], oi, k))
    # 去重（按坐标）
    uniq = {}
    for p, oi, k in cands:
        key = (round(p[0], 9), round(p[1], 9), round(p[2], 9))
        uniq[key] = (p, oi, k)
    return list(uniq.values())

# ======== 2D 快剪工具（用 PreparedGeometry） ========

def segment_intersects_any_polygon_2d(p_xy, q_xy, prepared_polys_neg):
    """
    用负 buffer 的 PreparedGeometry 做 2D 快剪：
    若线段与任意 poly_neg 相交 => True（被阻挡）
    """
    line = LineString([tuple(p_xy), tuple(q_xy)])
    for pre in prepared_polys_neg:
        if pre.intersects(line):
            return True
    return False

# ======== 3D 精测：封装（复用你已有的 slab 版） ========

def segment_aabb_intersect(p, q, bmin, bmax, eps=1e-9, inclusive=False):
    d = q - p
    bmin_ = bmin + eps
    bmax_ = bmax - eps
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < eps:
            if p[i] < bmin_[i] or p[i] > bmax_[i]:
                return False
            continue
        inv = 1.0 / d[i]
        t_enter = (bmin_[i] - p[i]) * inv
        t_exit  = (bmax_[i] - p[i]) * inv
        if t_enter > t_exit:
            t_enter, t_exit = t_exit, t_enter
        t0 = max(t0, t_enter)
        t1 = min(t1, t_exit)
        if t0 >= t1:
            return False
    return (t0 < 1.0) and (t1 > 0.0)

def line_intersects_box(p, q, obstacles_or_aabbs, eps=1e-6):
    """
    兼容两种输入：
    1) [(bmin, bmax), ...] 其中 bmin/bmax 为 3 维向量
    2) [(xmin, ymin, zmin, xmax, ymax, zmax), ...] 原始 obstacles 六元组
    内部仍调用你现有的 3D 相交判定（如 segment_aabb_intersect 或 SAT）
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    for item in obstacles_or_aabbs:
        # 形式 1：AABB 二元组
        if isinstance(item, (list, tuple)) and len(item) == 2:
            bmin = np.asarray(item[0], dtype=float)
            bmax = np.asarray(item[1], dtype=float)
        else:
            # 形式 2：原始六元组 obstacle
            # 允许是 list/tuple/np.ndarray，长度至少为 6
            xmin, ymin, zmin, xmax, ymax, zmax = float(item[0]), float(item[1]), float(item[2]), float(item[3]), float(item[4]), float(item[5])
            bmin = np.array([xmin, ymin, zmin], dtype=float)
            bmax = np.array([xmax, ymax, zmax], dtype=float)

        # 这里调用你现有的 3D 精测函数：
        # - 如果你现在用的是 slab：segment_aabb_intersect(p, q, bmin, bmax, eps)
        # - 如果你保留的是 SAT，就把下一行改成 SAT 的调用即可
        if segment_aabb_intersect(p, q, bmin, bmax, eps):
            return True

    return False


# 示例输入
if __name__ == '__main__':
    start,goal = [1, 1, 1], [40, 40, 40]
    obstacles = [
    (55, 20, 0, 70, 40, 40),
    (14, 14, 0, 34, 34, 40),
    ]
    intersecting = line_intersects_box(start, goal, obstacles)
    print("线段是否与任意一个长方体相交:", intersecting)


