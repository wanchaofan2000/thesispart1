import numpy as np
import matplotlib.pyplot as plt
import heapq
import time
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from interact import line_intersects_box
from A_star import heuristic_3d, a_star_search_3d
from obstacles import load_obstacles_from_file
from corner_plot import create_expanded_corners_3d, plot_obstacles_3d, create_corners_3d

expansion = 2

def load_path_from_file(file_path):
    path = []
    with open(file_path, 'r') as file:
        for line in file:
            x, y, z = map(float, line.strip().split(','))
            path.append((x, y, z))
    return path

obstacles = load_obstacles_from_file('obstacles40.txt')

nodes = set()
edges = {}
start = (-5, -5, 2)
goal = (410, 410, 30)
resolution = 1/4

# 假设路径数据存储在这些文件中
path1_file = 'path1.txt'
path2_file = 'path2.txt'
path3_file = 'path3.txt'

# 加载路径
path1 = load_path_from_file(path1_file)
path2 = load_path_from_file(path2_file)
path3 = load_path_from_file(path3_file)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
plot_obstacles_3d(ax, obstacles)

# 绘制path1，使用蓝色
path_x1, path_y1, path_z1 = zip(*path1)
ax.plot(path_x1, path_y1, path_z1, 'b-', linewidth=2, label='Proposed Approach')

# 绘制path2，使用橙色
path_x2, path_y2, path_z2 = zip(*path2)
ax.plot(path_x2, path_y2, path_z2, 'orange', linewidth=2, label='A*')

# 绘制path3，使用绿色
path_x3, path_y3, path_z3 = zip(*path3)
ax.plot(path_x3, path_y3, path_z3, 'g-', linewidth=2, label='VG')

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')

plt.legend()

plt.show()
