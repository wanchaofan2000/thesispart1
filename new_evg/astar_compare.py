# astar_compare_lazy_open.py
import os
import time
import heapq
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---- Matplotlib 中文显示（与原程序保持一致） ----
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ========= 数据与可视化 =========
def load_obstacles_from_file(path):
    """
    读取障碍物文件，每行 6 个浮点数：x1 y1 z1 x2 y2 z2
    自动整理 min/max，返回 [(x_min,y_min,z_min,x_max,y_max,z_max), ...]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    obstacles = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) < 6:
                continue
            x1, y1, z1, x2, y2, z2 = map(float, parts[:6])
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)
            z_min, z_max = min(z1, z2), max(z1, z2)
            obstacles.append((x_min, y_min, z_min, x_max, y_max, z_max))
    return obstacles


def create_corners_3d(x1, y1, z1, x2, y2, z2):
    """创建3D立方体的8个角点"""
    return [
        (x1, y1, z1),
        (x2, y1, z1),
        (x1, y2, z1),
        (x2, y2, z1),
        (x1, y1, z2),
        (x2, y1, z2),
        (x1, y2, z2),
        (x2, y2, z2)
    ]


def plot_obstacles_3d(ax, obstacles):
    """绘制3D障碍物（半透明立方体）"""
    for (x1, y1, z1, x2, y2, z2) in obstacles:
        corners = create_corners_3d(x1, y1, z1, x2, y2, z2)
        faces = [
            [corners[0], corners[1], corners[5], corners[4]],  # bottom
            [corners[2], corners[3], corners[7], corners[6]],  # top
            [corners[0], corners[1], corners[3], corners[2]],  # front
            [corners[4], corners[5], corners[7], corners[6]],  # back
            [corners[0], corners[2], corners[6], corners[4]],  # left
            [corners[1], corners[3], corners[7], corners[5]]   # right
        ]
        poly3d = Poly3DCollection(faces, facecolors='red', linewidths=1, edgecolors='r', alpha=.25)
        ax.add_collection3d(poly3d)


# ========= A* 基本组件 =========
def euclidean_heuristic(a, b):
    """欧氏距离启发函数 h(n)"""
    return np.linalg.norm(np.array(a) - np.array(b))


def is_valid_position(pos, obstacles):
    """
    位置是否合法：在全局边界内，且不在任何障碍物 AABB 内（闭区间判断）
    注意：这里与原实现一致，仅做“点内碰撞”检查，不做“边穿越”检查。
    """
    x, y, z = pos

    # 全局边界（与原代码一致）
    if x < 0 or y < 0 or z < 0:
        return False
    if x > 800 or y > 800 or z > 50:
        return False

    # 点是否落入任一 AABB（闭区间）
    for (x_min, y_min, z_min, x_max, y_max, z_max) in obstacles:
        if (x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max):
            return False

    return True


# ========= 仅改动这里：open set 懒惰删除 =========
def a_star_search(start, goal, obstacles, resolution=1.0):
    """
    栅格化 A*（欧氏启发、26 邻接、步长=resolution）。
    仅修改 open set 的维护方式为“懒惰删除”，避免 O(N) 扫描更新。
    """
    print(f"运行栅格化A*算法（分辨率: {resolution}）...")
    start_time = time.time()

    # 26 个方向
    directions = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                directions.append((dx, dy, dz))

    # A* 基本表
    came_from = {}
    g_score = {start: 0.0}
    f_start = euclidean_heuristic(start, goal)
    f_score = {start: f_start}

    # --- 懒惰删除：open_set 允许重复入堆，pop 时用 f_score 判过期 ---
    open_set = []
    heapq.heappush(open_set, (f_start, start))

    closed_set = set()

    while open_set:
        current_f, current = heapq.heappop(open_set)

        # 跳过过期条目（关键：不再线性查找/更新）
        # 说明：若存在更优的 f_score[current]，那这个被 pop 出来的就是旧版本，直接丢弃
        if current_f > f_score.get(current, float("inf")) + 1e-12:
            continue

        if current == goal:
            # 回溯路径
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()

            elapsed_time = time.time() - start_time

            # 计算路径长度
            path_length = 0.0
            for i in range(len(path) - 1):
                path_length += np.linalg.norm(np.array(path[i + 1]) - np.array(path[i]))

            print(f"  找到路径！")
            print(f"  节点数: {len(closed_set) + len(open_set)}")  # 与原统计口径保持一致
            print(f"  路径长度: {path_length:.2f}m")
            print(f"  运行时间: {elapsed_time:.4f}秒")
            return path

        # 标记扩展
        closed_set.add(current)

        # 扩展邻居
        x, y, z = current
        for dx, dy, dz in directions:
            neighbor = (x + dx * resolution, y + dy * resolution, z + dz * resolution)

            if not is_valid_position(neighbor, obstacles):
                continue
            if neighbor in closed_set:
                continue

            # 移动代价（与原一致：直线/面对角/体对角）
            s = abs(dx) + abs(dy) + abs(dz)
            if s == 3:
                step_cost = np.sqrt(3) * resolution
            elif s == 2:
                step_cost = np.sqrt(2) * resolution
            else:
                step_cost = 1.0 * resolution

            tentative_g = g_score[current] + step_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                fn = tentative_g + euclidean_heuristic(neighbor, goal)
                f_score[neighbor] = fn

                # 懒惰删除策略：不在堆内“修改”，而是直接 push 新条目
                heapq.heappush(open_set, (fn, neighbor))

    # 未找到路径
    elapsed_time = time.time() - start_time
    print("  未找到路径")
    print(f"  运行时间: {elapsed_time:.4f}秒")
    return None


def main():
    # 加载障碍物（当前目录找不到则尝试上一级）
    try:
        obstacles = load_obstacles_from_file('obstacles40.txt')
    except FileNotFoundError:
        obstacles = load_obstacles_from_file(os.path.join('..', 'obstacles40.txt'))

    # 起点与终点（与原程序一致）
    start = (0.0, 0.0, 10.0)
    goal = (780.0, 780.0, 40.0)

    # 可选分辨率（与原程序一致）
    resolutions = [1.0, 2.0, 5.0, 10.0, 20.0]

    print("=" * 60)
    print("栅格化A*路径规划")
    print("=" * 60)
    print(f"起点: {start}")
    print(f"终点: {goal}")
    print(f"障碍物数量: {len(obstacles)}\n")

    # 选择分辨率
    print("可选的分辨率:")
    for i, res in enumerate(resolutions):
        print(f"  {i+1}. {res} (分辨率越小，精度越高，运行时间越长)")
    while True:
        try:
            choice = input(f"\n请选择分辨率 (1-{len(resolutions)}) 或直接输入自定义分辨率: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(resolutions):
                resolution = resolutions[int(choice) - 1]
                break
            else:
                resolution = float(choice)
                if resolution > 0:
                    break
                print("分辨率必须大于0")
        except ValueError:
            print("请输入有效的数字")

    print(f"\n选择的分辨率: {resolution}\n")

    # 运行 A*
    path = a_star_search(start, goal, obstacles, resolution)

    # 可视化
    # 轴范围（包含起终点与障碍物坐标）
    x_values = [start[0], goal[0]] + [x for (x_min, _, _, x_max, _, _) in obstacles for x in (x_min, x_max)]
    y_values = [start[1], goal[1]] + [y for (_, y_min, _, _, y_max, _) in obstacles for y in (y_min, y_max)]
    z_values = [start[2], goal[2]] + [z for (_, _, z_min, _, _, z_max) in obstacles for z in (z_min, z_max)]
    x_min, x_max = max(0, min(x_values) - 10), min(800, max(x_values) + 10)
    y_min, y_max = max(0, min(y_values) - 10), min(800, max(y_values) + 10)
    z_min, z_max = max(0, min(z_values) - 5),  min(50,  max(z_values) + 5)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    plot_obstacles_3d(ax, obstacles)

    if path:
        # 保存路径
        filename = f'astar_path_res{resolution}.txt'
        with open(filename, 'w') as f:
            for (x, y, z) in path:
                f.write(f"{x}, {y}, {z}\n")
        print(f"路径已保存到 {filename}")

        # 画路径
        xs, ys, zs = zip(*path)
        ax.plot(xs, ys, zs, linewidth=2, label='A*路径')
    else:
        print("未找到路径")

    # 起终点
    ax.scatter([start[0]], [start[1]], [start[2]], s=100, color='green', label='起点')
    ax.scatter([goal[0]], [goal[1]], [goal[2]], s=100, color='red', label='终点')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'栅格化A*路径规划结果 (分辨率: {resolution})')
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
