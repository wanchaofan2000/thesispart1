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

# 加载障碍物数据
obstacles = load_obstacles_from_file('obstacles20.txt')

nodes = set()
edges = {}
start = (-5, -5, 2)
goal = (410, 410, 30)

def generate_cut_nodes(expanded_corners, z):
    nodes = []
    for x, y, _ in expanded_corners:
        nodes.append((x, y, z))
    return nodes

def build_nodes_edges_levg(obstacles, start, goal):
    nodes = {start, goal}
    edges = {start: [], goal: []}
    K_previous = {start}
    all_visible_nodes = {start}
    
    z0 = 10
    heights = [obs[5] for obs in obstacles]
    heights.sort()
    z_25 = heights[int(0.25 * len(heights))] + expansion + 0.01
    z_50 = heights[int(0.50 * len(heights))] + expansion + 0.01
    z_75 = heights[int(0.75 * len(heights))] + expansion + 0.01

    cut_planes = [z0, z_25, z_50, z_75]
    
    while K_previous:
        K_current = set()
        for j in K_previous:
            if line_of_sight(j, goal, obstacles):
                edges[j].append((goal, heuristic_3d(j, goal, k1=1, k2=1)))
            else:
                for p, obstacle in enumerate(obstacles):
                    expanded_corners = create_expanded_corners_3d(*obstacle)
                    for z in cut_planes:
                        if obstacle[2] <= z <= obstacle[5]:  # 检查平面是否与障碍物相交
                            cut_nodes = generate_cut_nodes(expanded_corners, z)
                            for corner in cut_nodes:
                                if corner not in all_visible_nodes:
                                    if line_of_sight(j, corner, obstacles):
                                        nodes.add(corner)
                                        if corner not in edges:
                                            edges[corner] = []
                                        edges[j].append((corner, heuristic_3d(j, corner, k1=1, k2=1)))
                                        K_current.add(corner)
                                        all_visible_nodes.add(corner)
        K_previous = K_current

    return nodes, edges

# 改进后的绘制分层平面和节点的函数
def plot_layers_and_nodes(ax, nodes, cut_planes, start, goal):
    # 设置x, y 坐标范围
    x_min, x_max = -10, 420  # x坐标范围
    y_min, y_max = -10, 420  # y坐标范围
    
    # 绘制水平切割平面
    for z in cut_planes:
        # 创建矩形平面的四个角点
        verts = [[(x_min, y_min, z), (x_min, y_max, z), (x_max, y_max, z), (x_max, y_min, z)]]
        ax.add_collection3d(Poly3DCollection(verts, color='gray', alpha=0.3))  # 添加带有透明度的切割平面
    
    # 绘制节点
    for node in nodes:
        ax.scatter(node[0], node[1], node[2], color='blue', s=50, label='Nodes')  # 用蓝色的点绘制节点

        
start_time = time.time()  # 记录开始时间

nodes, edges = build_nodes_edges_levg(obstacles, start, goal)

path = a_star_search_3d(start, goal, nodes, edges)

end_time = time.time()  # 记录结束时间
elapsed_time = end_time - start_time  # 计算路径规划时长

# 创建绘图
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 定义分层高度
z0 = 10
heights = [obs[5] for obs in obstacles]
heights.sort()
z_25 = heights[int(0.25 * len(heights))] + expansion + 0.01
z_50 = heights[int(0.50 * len(heights))] + expansion + 0.01
z_75 = heights[int(0.75 * len(heights))] + expansion + 0.01

cut_planes = [z0, z_25, z_50, z_75]

# 绘制障碍物
plot_obstacles_3d(ax, obstacles)

# 绘制分层平面和节点
plot_layers_and_nodes(ax, nodes, cut_planes, start, goal)

# 绘制路径
if path:
    path_x, path_y, path_z = zip(*path)
    ax.plot(path_x, path_y, path_z, 'b-', linewidth=2, label='Path')

# 展示图形
plt.show()

# 输出路径规划信息
num_nodes = len(nodes)
num_edges = sum(len(v) for v in edges.values())
print(f"Number of nodes: {num_nodes}")
print(f"Number of edges: {num_edges}")
print(f"Path planning time: {elapsed_time:.4f} seconds")

# 计算路径成本
total_time_cost, total_energy_cost = calculate_path_costs(path)
print(f"Total Time Cost: {total_time_cost:.4f} seconds")
print(f"Total Energy Cost: {total_energy_cost:.4f} units")

# 将路径保存到文件
with open('path1.txt', 'w') as file:
    for point in path:
        # 假设每个点是一个坐标元组(x, y, z)
        line = f"{point[0]}, {point[1]}, {point[2]}\n"
        file.write(line)

print("Path has been saved to path1.txt")
