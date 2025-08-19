import numpy as np
import matplotlib.pyplot as plt

# 数据
method = np.array([[0.117, 30.476, 705.627], [1.117, 31.125, 720.55], [12.006, 30.821, 713.543]])
a_star = np.array([[0.270, 30.974, 717.058], [0.334, 31.432, 727.602], [0.521, 30.916, 715.740]])
vg = np.array([[6.178, 30.26, 700.642], [50.009, 30.676, 709.653], [228.451, 30.204, 699.364]])

# 障碍物数量
obstacle_counts = ['10', '20', '40']

# 提取路径用时和路径能量消耗
time_method = method[:, 1]
energy_method = method[:, 2]

time_a_star = a_star[:, 1]
energy_a_star = a_star[:, 2]

time_vg = vg[:, 1]
energy_vg = vg[:, 2]

plt.figure(figsize=(7, 6))  # 创建新的图形窗口
plt.plot(obstacle_counts, time_method, label='Proposed Method', marker='o')
plt.plot(obstacle_counts, time_a_star, label='A*', marker='o')
plt.plot(obstacle_counts, time_vg, label='VG', marker='o')
plt.xlabel('Obstacle Count', fontsize=14)
plt.ylabel('Time Consumption (s)', fontsize=14)
plt.ylim(bottom=np.min([time_method, time_a_star, time_vg]) * 0.75, top=np.max([time_method, time_a_star, time_vg]) * 1.05)
plt.legend()
plt.tight_layout()
plt.show()  # 显示第一张图

plt.figure(figsize=(7, 6))  # 创建另一个新的图形窗口
plt.plot(obstacle_counts, energy_method, label='Proposed Method', marker='o')
plt.plot(obstacle_counts, energy_a_star, label='A*', marker='o')
plt.plot(obstacle_counts, energy_vg, label='VG', marker='o')
plt.xlabel('Obstacle Count', fontsize=14)
plt.ylabel('Energy Consumption', fontsize=14)
plt.ylim(bottom=np.min([energy_method, energy_a_star, energy_vg]) * 0.75, top=np.max([energy_method, energy_a_star, energy_vg]) * 1.05)
plt.legend()
plt.tight_layout()
plt.show()  # 显示第二张图