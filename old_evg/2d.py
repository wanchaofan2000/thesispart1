import numpy as np
import matplotlib.pyplot as plt
import heapq

def create_expanded_corners(x, y, size, expansion):
    """ 创建扩展后的角点 """
    return [
        (x - size/2 - expansion, y - size/2 - expansion),
        (x + size/2 + expansion, y - size/2 - expansion),
        (x - size/2 - expansion, y + size/2 + expansion),
        (x + size/2 + expansion, y + size/2 + expansion)
    ]

def create_corners(x, y, size):
    return [
        (x - size/2, y - size/2),
        (x + size/2, y - size/2),
        (x - size/2, y + size/2),
        (x + size/2, y + size/2)
    ]


def plot_obstacles(ax, obstacles):
    """ 绘制障碍物和它们的扩展 """
    for (x, y, size, expansion) in obstacles:
        square = plt.Rectangle((x - size / 2, y - size / 2), size, size, fc='red', alpha=0.5)
        ax.add_patch(square)

def line_of_sight(p1, p2, obstacles):
    for x, y, size, expansion in obstacles:
        corners = create_corners(x, y, size)
        edges = [
            (corners[0], corners[1]),
            (corners[1], corners[3]),
            (corners[3], corners[2]),
            (corners[2], corners[0])
        ]
        for edge in edges:
            if do_intersect(p1, p2, edge[0], edge[1]):
                return False
    return True

def do_intersect(p1, q1, p2, q2):
    """ 判断两线段是否相交 """
    def orientation(p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        return 0 if val == 0 else 1 if val > 0 else 2

    def on_segment(p, q, r):
        if min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]):
            return True
        return False

    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(p1, q1, p2): return True
    if o2 == 0 and on_segment(p1, q1, q2): return True
    if o3 == 0 and on_segment(p2, q2, p1): return True
    if o4 == 0 and on_segment(p2, q2, q1): return True

    return False

def heuristic(a, b):
    """ 启发式函数：使用欧几里得距离 """
    return np.sqrt((b[0] - a[0])**2 + (b[1] - a[1])**2)

def a_star_search(start, goal, nodes, edges):
    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal), start))
    came_from = {}
    cost_so_far = {start: 0}

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current == goal:
            path = []
            while current in came_from:  # 只有当 current 存在于 came_from 中时才进行
                path.append(current)
                current = came_from[current]
            path.append(start)  # 直接添加起点
            path.reverse()
            return path

        for neighbor, cost in edges[current]:
            new_cost = cost_so_far[current] + cost
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic(neighbor, goal)
                heapq.heappush(open_heap, (priority, neighbor))
                came_from[neighbor] = current

    return None

# 设置障碍物和节点
expansion = 2
obstacles = [(50, 50, 10, expansion), (20, 20, 10, expansion), (80, 20, 10, expansion)]
nodes = set()
edges = {}
start = (5, 5)
goal = (80, 80)

for obs in obstacles:
    corners = create_expanded_corners(*obs)
    for corner in corners:
        nodes.add(corner)
        if corner not in edges:
            edges[corner] = []
edges[goal] = []

# 创建节点间的边
for n1 in nodes:
    for n2 in nodes:
        if n1 != n2 and line_of_sight(n1, n2, obstacles):
            edges[n1].append((n2, heuristic(n1, n2)))

nodes.add(start)
nodes.add(goal)

edges[start] = [(n, heuristic(start, n)) for n in nodes if n != start and line_of_sight(start, n, obstacles)]

filtered_nodes = nodes - {start}

for filtered_node in filtered_nodes:
    if line_of_sight(filtered_node, goal, obstacles):
        edges[filtered_node].append((goal, heuristic(filtered_node, goal)))

# 执行 A* 搜索
path = a_star_search(start, goal, nodes, edges)

# 绘制结果
fig, ax = plt.subplots()
plot_obstacles(ax, obstacles)
for n1, connections in edges.items():
    for n2, _ in connections:
        ax.plot([n1[0], n2[0]], [n1[1], n2[1]], 'g--', alpha=0.5)
for node in nodes:
    ax.plot(node[0], node[1], 'ko')

if path:
    path_x, path_y = zip(*path)
    ax.plot(path_x, path_y, 'b-', linewidth=2)  # 蓝线表示找到的路径

plt.show()
