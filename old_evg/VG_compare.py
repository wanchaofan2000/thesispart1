import numpy as np
import matplotlib.pyplot as plt
import heapq
import time
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from interact import line_intersects_box
from A_star import heuristic_3d, a_star_search_3d, calculate_path_costs
from obstacles import load_obstacles_from_file
from corner_plot import create_expanded_corners_3d, plot_obstacles_3d

expansion = 2

def line_of_sight(p1, p2, obstacles):
    return not line_intersects_box(p1, p2, obstacles)

obstacles = load_obstacles_from_file('obstacles40.txt')

nodes = set()
edges = {}
start = (-5, -5, 2)
goal = (410, 410, 30)

start_time = time.time()  # 记录开始时间

# 定义切面
z0 = 10
heights = [obs[5] for obs in obstacles]
heights.sort()
z_25 = heights[int(0.25 * len(heights))] + expansion + 0.01
z_50 = heights[int(0.50 * len(heights))] + expansion + 0.01
z_75 = heights[int(0.75 * len(heights))] + expansion + 0.01

cut_planes = [z0, z_25, z_50, z_75]

# 基本的VG算法生成节点和边
for obs in obstacles:
    corners = create_expanded_corners_3d(*obs)
    for corner in corners:
        nodes.add(corner)
        if corner not in edges:
            edges[corner] = []

# 生成切面与障碍物相交的节点
for obs in obstacles:
    x_min, y_min, z_min, x_max, y_max, z_max,exp = obs
    x_min -= exp
    y_min -= exp
    x_max += exp
    y_max += exp
    for z in cut_planes:
        if z_min < z < z_max:
            nodes.add((x_min, y_min, z))
            nodes.add((x_min, y_max, z))
            nodes.add((x_max, y_min, z))
            nodes.add((x_max, y_max, z))
            if (x_min, y_min, z) not in edges:
                edges[(x_min, y_min, z)] = []
            if (x_min, y_max, z) not in edges:
                edges[(x_min, y_max, z)] = []
            if (x_max, y_min, z) not in edges:
                edges[(x_max, y_min, z)] = []
            if (x_max, y_max, z) not in edges:
                edges[(x_max, y_max, z)] = []

edges[goal] = []

for n1 in nodes:
    for n2 in nodes:
        if n1 != n2 and line_of_sight(n1, n2, obstacles):
            edges[n1].append((n2, heuristic_3d(n1, n2)))

nodes.add(start)
nodes.add(goal)

edges[start] = [(n, heuristic_3d(start, n)) for n in nodes if n != start and line_of_sight(start, n, obstacles)]
filtered_nodes = nodes - {start} - {goal}

for filtered_node in filtered_nodes:
    if line_of_sight(filtered_node, goal, obstacles):
        edges[filtered_node].append((goal, heuristic_3d(filtered_node, goal)))

path = a_star_search_3d(start, goal, nodes, edges)

end_time = time.time()  # 记录结束时间
elapsed_time = end_time - start_time  # 计算路径规划时长

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
plot_obstacles_3d(ax, obstacles)

if path:
    path_x, path_y, path_z = zip(*path)
    ax.plot(path_x, path_y, path_z, 'b-', linewidth=2)

num_nodes = len(nodes)
num_edges = sum(len(v) for v in edges.values())

print(f"Number of nodes: {num_nodes}")
print(f"Number of edges: {num_edges}")
print(f"Path planning time: {elapsed_time:.4f} seconds")
total_time_cost, total_energy_cost = calculate_path_costs(path)
print(f"Total Time Cost: {total_time_cost:.4f} seconds")
print(f"Total Energy Cost: {total_energy_cost:.4f} units")

with open('path3.txt', 'w') as file:
    for point in path:
        # 假设每个点是一个坐标元组(x, y, z)
        line = f"{point[0]}, {point[1]}, {point[2]}\n"
        file.write(line)

plt.show()
