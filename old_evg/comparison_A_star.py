import numpy as np
import matplotlib.pyplot as plt
from heapq import heappop, heappush
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from obstacles import load_obstacles_from_file
from A_star import calculate_path_costs
import time

def create_corners_3d(x1, y1, z1, x2, y2, z2):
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
    for (x1, y1, z1, x2, y2, z2, expansion) in obstacles:
        corners = create_corners_3d(x1, y1, z1, x2, y2, z2)
        faces = [
            [corners[0], corners[1], corners[5], corners[4]],  # bottom face
            [corners[2], corners[3], corners[7], corners[6]],  # top face
            [corners[0], corners[1], corners[3], corners[2]],  # front face
            [corners[4], corners[5], corners[7], corners[6]],  # back face
            [corners[0], corners[2], corners[6], corners[4]],  # left face
            [corners[1], corners[3], corners[7], corners[5]]   # right face
        ]
        poly3d = Poly3DCollection(faces, facecolors='red', linewidths=1, edgecolors='r', alpha=.25)
        ax.add_collection3d(poly3d)

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

def is_in_obstacle(x, y, z, obstacles):
    for (x_min, y_min, z_min, x_max, y_max, z_max, expansion) in obstacles:
        if (x_min - expansion) <= x <= (x_max + expansion) and (y_min - expansion) <= y <= (y_max + expansion) and (z_min - expansion) <= z <= (z_max + expansion):
            return True
    return False

def a_star_search(start, goal, obstacles, resolution):
    open_set = []
    heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    directions = [(dx, dy, dz) for dx in [-1, 0, 1] for dy in [-1, 0, 1] for dz in [-1, 0, 1] if not (dx == 0 and dy == 0 and dz == 0)]
    
    while open_set:
        _, current = heappop(open_set)
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        for direction in directions:
            neighbor = (current[0] + direction[0] * resolution, current[1] + direction[1] * resolution, current[2] + direction[2] * resolution)
            if is_in_obstacle(neighbor[0], neighbor[1], neighbor[2], obstacles):
                continue
            tentative_g_score = g_score[current] + np.sqrt(sum((d * resolution) ** 2 for d in direction))
            if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heappush(open_set, (f_score[neighbor], neighbor))
    
    return None

# 加载障碍物数据
obstacles = load_obstacles_from_file('obstacles40.txt')
start = (-5, -5, 2)
goal = (410, 410, 30)

# 分辨率列表
resolutions = [1/4, 1/8, 1/16, 1/32]

# 记录用时的字典
time_records = {}

# 定义速度和能量代价系数
horizontal_speed = 23  # 水平速度
ascent_speed = 6  # 上升速度
descent_speed = 5  # 下降速度
vertical_energy_cost = 4  # 垂直方向能量代价系数
horizontal_energy_cost = 1  # 水平方向能量代价系数

# 启发式函数
def heuristic_3d(a, b, k1=1, k2=1):
    horizontal_distance = np.sqrt((b[0] - a[0])**2 + (b[1] - a[1])**2)
    vertical_distance = abs(b[2] - a[2])

    # 计算时间代价
    if b[2] > a[2]:  # 上升
        time_cost = horizontal_distance / horizontal_speed + vertical_distance / ascent_speed
    else:  # 下降
        time_cost = horizontal_distance / horizontal_speed + vertical_distance / descent_speed

    # 计算能量代价
    energy_cost = vertical_distance * vertical_energy_cost + horizontal_distance * horizontal_energy_cost

    # 计算加权总代价
    total_cost = k1 * time_cost + k2 * energy_cost
    return total_cost

for resolution in resolutions:
    start_time = time.time()
    path = a_star_search(start, goal, obstacles, resolution)
    end_time = time.time()
    elapsed_time = end_time - start_time
    time_records[resolution] = elapsed_time
    print(f"Resolution: {resolution}, Time: {elapsed_time:.4f} seconds")

path = a_star_search(start, goal, obstacles, resolutions[0])

# 计算轴的范围
x_values = [start[0], goal[0]] + [x for (x_min, _, _, x_max, _, _, _) in obstacles for x in (x_min, x_max)]
y_values = [start[1], goal[1]] + [y for (_, y_min, _, _, y_max, _, _) in obstacles for y in (y_min, y_max)]
z_values = [start[2], goal[2]] + [z for (_, _, z_min, _, _, z_max, _) in obstacles for z in (z_min, z_max)]

x_min, x_max = min(x_values), max(x_values)
y_min, y_max = min(y_values), max(y_values)
z_min, z_max = min(z_values), max(z_values)

# 创建3D图形窗口
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 绘制障碍物
plot_obstacles_3d(ax, obstacles)

# 设置轴的范围
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_zlim(z_min, z_max)

# 绘制最后一次路径
if path:
    path_x, path_y, path_z = zip(*path)
    ax.plot(path_x, path_y, path_z, 'b-', linewidth=2)
    total_time_cost, total_energy_cost = calculate_path_costs(path)
    print(f"Total Time Cost: {total_time_cost:.4f} seconds")
    print(f"Total Energy Cost: {total_energy_cost:.4f} units")
else:
    print("No path found")

with open('path2.txt', 'w') as file:
    for point in path:
        # 假设每个点是一个坐标元组(x, y, z)
        line = f"{point[0]}, {point[1]}, {point[2]}\n"
        file.write(line)

plt.show()
