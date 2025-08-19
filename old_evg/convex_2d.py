import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import networkx as nx

# 定义障碍物（凸多边形）的顶点
obstacles = [
    np.array([[1, 1], [1, 2], [2, 2], [2, 1]]),
    np.array([[3, 1], [3, 2], [4, 2], [4, 1]]),
    np.array([[1, 3], [1, 4], [2, 4], [2, 3]])
]

# 起点和终点
start = np.array([0, 0])
end = np.array([5, 5])

# 绘制环境
fig, ax = plt.subplots()
ax.plot(start[0], start[1], 'go')  # 起点
ax.plot(end[0], end[1], 'ro')  # 终点

# 绘制障碍物
for obs in obstacles:
    hull = ConvexHull(obs)
    for simplex in hull.simplices:
        ax.plot(obs[simplex, 0], obs[simplex, 1], 'k-')

# 获取所有点（起点、终点、障碍物顶点）
points = [start, end]
for obs in obstacles:
    points.extend(obs)
points = np.array(points)

def do_lines_intersect(p1, p2, q1, q2):
    # 判断线段(p1, p2)和线段(q1, q2)是否相交
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    return ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2)

# 构建可见性图
G = nx.Graph()
for i, p1 in enumerate(points):
    for j, p2 in enumerate(points):
        if i != j:
            # 检查p1到p2的线段是否与任何障碍物相交
            intersect = False
            for obs in obstacles:
                for k in range(len(obs)):
                    q1 = obs[k]
                    q2 = obs[(k + 1) % len(obs)]
                    if do_lines_intersect(p1, p2, q1, q2):
                        intersect = True
                        break
                if intersect:
                    break
            if not intersect:
                distance = np.linalg.norm(p1 - p2)
                G.add_edge(tuple(p1), tuple(p2), weight=distance)

# 使用Dijkstra算法进行路径规划
shortest_path = nx.dijkstra_path(G, tuple(start), tuple(end))

# 绘制可见性图和最短路径
for edge in G.edges:
    ax.plot([edge[0][0], edge[1][0]], [edge[0][1], edge[1][1]], 'b--', alpha=0.5)

# 绘制最短路径
path_points = np.array(shortest_path)
ax.plot(path_points[:, 0], path_points[:, 1], 'r-', linewidth=2)

plt.show()
