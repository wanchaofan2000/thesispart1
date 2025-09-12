import numpy as np
import matplotlib.pyplot as plt
import time
import heapq
import os
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from obstacles import load_obstacles_from_file
from choose_obs import choosing_obstacles, obstacle_expansion
from corner_plot import plot_obstacles_3d
from build_graph import build_evg_graph
from calculate_search import a_star_search_3d, calculate_cost, calculate_energy_only

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class ResultComparison:
    def __init__(self, obstacles_file='obstacles40.txt'):
        # 尝试从当前目录和上级目录加载文件
        try:
            self.obstacles = load_obstacles_from_file(obstacles_file)
        except FileNotFoundError:
            # 如果当前目录没有，尝试上级目录
            parent_path = os.path.join('..', obstacles_file)
            self.obstacles = load_obstacles_from_file(parent_path)
        
        self.start = (0, 0, 10)
        self.goal = (780, 780, 40)
        self.expansion = 2
        
        # 筛选和扩展障碍物
        self.obstacles_final = choosing_obstacles(self.start, self.goal, self.obstacles)
        self.obstacles_final = obstacle_expansion(self.obstacles_final, self.expansion)
        self.obstacles = obstacle_expansion(self.obstacles, self.expansion)
        
        # 结果存储
        self.results = {}
    
    def improved_evg(self):
        """改进的可视图方法（EVG）"""
        print("运行改进的可视图方法（EVG）...")
        start_time = time.time()
        
        # 建图
        nodes, edges = build_evg_graph(self.obstacles_final, self.start, self.goal)
        
        # 路径搜索
        path = a_star_search_3d(self.start, self.goal, nodes, edges)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        if path:
            # 计算路径能量消耗
            total_energy = 0
            for i in range(len(path) - 1):
                total_energy += calculate_energy_only(path[i], path[i + 1])
            
            # 计算路径长度
            path_length = 0
            for i in range(len(path) - 1):
                path_length += np.linalg.norm(np.array(path[i + 1]) - np.array(path[i]))
            
            self.results['evg'] = {
                'path': path,
                'time': elapsed_time,
                'nodes': len(nodes),
                'edges': sum(len(v) for v in edges.values()),
                'path_length': path_length,
                'total_energy': total_energy,
                'path_points': len(path)
            }
            print(f"  节点数: {len(nodes)}, 边数: {sum(len(v) for v in edges.values())}")
            print(f"  路径长度: {path_length:.2f}m, 能量消耗: {total_energy:.2f} J")
            print(f"  运行时间: {elapsed_time:.4f}秒")
        else:
            print("  未找到路径")
            self.results['evg'] = None
    
    def basic_vg(self):
        """基本的VG图建图和搜索"""
        print("运行基本的VG图建图和搜索...")
        start_time = time.time()
        
        def line_of_sight(p1, p2, obstacles):
            """检查两点之间是否有视线"""
            # 使用与build_evg_graph相同的线段-AABB相交检测
            def segment_aabb_intersect(p, q, bmin, bmax, eps=1e-9, inclusive=False):
                p = np.asarray(p, dtype=float)
                q = np.asarray(q, dtype=float)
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
                P = np.array(p, dtype=float)
                Q = np.array(q, dtype=float)
                seg_min = np.minimum(P, Q)
                seg_max = np.maximum(P, Q)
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
            
            return not segment_intersects_any_aabb(p1, p2, obstacles)
        
        # 生成节点（障碍物角点）
        nodes = set()
        edges = {}
        
        # 添加起点和终点
        nodes.add(self.start)
        nodes.add(self.goal)
        edges[self.start] = []
        edges[self.goal] = []
        
        # 添加障碍物角点
        for obs in self.obstacles:
            x_min, y_min, z_min, x_max, y_max, z_max = obs
            corners = [
                (x_min, y_min, z_min),
                (x_max, y_min, z_min),
                (x_min , y_max, z_min),
                (x_max , y_max, z_min),
                (x_min , y_min, z_max),
                (x_max , y_min, z_max),
                (x_min , y_max, z_max),
                (x_max , y_max, z_max)
            ]
            
            for corner in corners:
                nodes.add(corner)
                if corner not in edges:
                    edges[corner] = []
        
        # 生成边（视线连接）
        node_list = list(nodes)
        for i, node1 in enumerate(node_list):
            for j, node2 in enumerate(node_list[i+1:], i+1):
                if line_of_sight(node1, node2, self.obstacles):
                    cost = calculate_cost(node1, node2)
                    edges[node1].append((node2, cost))
                    edges[node2].append((node1, cost))
        
        # 路径搜索
        path = a_star_search_3d(self.start, self.goal, nodes, edges)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        if path:
            # 计算路径能量消耗
            total_energy = 0
            for i in range(len(path) - 1):
                total_energy += calculate_energy_only(path[i], path[i + 1])
            
            # 计算路径长度
            path_length = 0
            for i in range(len(path) - 1):
                path_length += np.linalg.norm(np.array(path[i + 1]) - np.array(path[i]))
            
            self.results['basic_vg'] = {
                'path': path,
                'time': elapsed_time,
                'nodes': len(nodes),
                'edges': sum(len(v) for v in edges.values()),
                'path_length': path_length,
                'total_energy': total_energy,
                'path_points': len(path)
            }
            print(f"  节点数: {len(nodes)}, 边数: {sum(len(v) for v in edges.values())}")
            print(f"  路径长度: {path_length:.2f}m, 能量消耗: {total_energy:.2f} J")
            print(f"  运行时间: {elapsed_time:.4f}秒")
        else:
            print("  未找到路径")
            self.results['basic_vg'] = None
    
    def grid_astar(self, resolution=5.0):
        """栅格化A*算法"""
        print(f"运行栅格化A*算法（分辨率: {resolution}）...")
        start_time = time.time()
        
        def euclidean_heuristic(a, b):
            return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2 + (a[2] - b[2])**2)
        
        def is_collision_free(point, obstacles):
            """检查点是否与障碍物碰撞"""
            x, y, z = point
            for (x_min, y_min, z_min, x_max, y_max, z_max) in obstacles:
                if x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max:
                    return False
            return True
        
        # 26个方向
        directions = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    directions.append((dx, dy, dz))
        
        # A*基本表
        came_from = {}
        g_score = {self.start: 0.0}
        f_start = euclidean_heuristic(self.start, self.goal)
        f_score = {self.start: f_start}
        
        # 懒惰删除：open_set允许重复入堆，pop时用f_score判过期
        open_set = []
        heapq.heappush(open_set, (f_start, self.start))
        
        closed_set = set()
        
        while open_set:
            current_f, current = heapq.heappop(open_set)
            
            # 跳过过期条目
            if current_f > f_score.get(current, float("inf")) + 1e-12:
                continue
            
            if current == self.goal:
                # 回溯路径
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                
                end_time = time.time()
                elapsed_time = end_time - start_time
                
                # 计算路径长度
                path_length = 0.0
                for i in range(len(path) - 1):
                    path_length += euclidean_heuristic(path[i], path[i + 1])
                
                # 计算路径能量消耗（使用calculate_energy_only函数）
                total_energy = 0
                for i in range(len(path) - 1):
                    total_energy += calculate_energy_only(path[i], path[i + 1])
                
                self.results['grid_astar'] = {
                    'path': path,
                    'time': elapsed_time,
                    'resolution': resolution,
                    'path_length': path_length,
                    'total_energy': total_energy,
                    'path_points': len(path)
                }
                print(f"  分辨率: {resolution}")
                print(f"  路径长度: {path_length:.2f}m, 能量消耗: {total_energy:.2f} J")
                print(f"  运行时间: {elapsed_time:.4f}秒")
                return
            
            closed_set.add(current)
            
            # 探索邻居
            for direction in directions:
                neighbor = (
                    current[0] + direction[0] * resolution,
                    current[1] + direction[1] * resolution,
                    current[2] + direction[2] * resolution
                )
                
                if neighbor in closed_set:
                    continue
                
                if not is_collision_free(neighbor, self.obstacles):
                    continue
                
                # 计算移动成本
                move_cost = euclidean_heuristic(current, neighbor)
                tentative_g_score = g_score[current] + move_cost
                
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + euclidean_heuristic(neighbor, self.goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        # 未找到路径
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"  未找到路径，运行时间: {elapsed_time:.4f}秒")
        self.results['grid_astar'] = None
    
    def run_comparison(self, astar_resolution=5.0):
        """运行三种方法的对比实验"""
        print("=" * 60)
        print("三种路径规划方法对比实验")
        print("=" * 60)
        
        # 运行三种方法
        self.improved_evg()
        print()
        
        self.basic_vg()
        print()
        
        self.grid_astar(astar_resolution)
        print()
        
        # 输出对比结果
        self.print_comparison_results()
        
        # 绘制对比图
        self.plot_comparison()
    
    def print_comparison_results(self):
        """打印对比结果"""
        print("=" * 60)
        print("对比结果汇总")
        print("=" * 60)
        
        methods = {
            'evg': '改进的可视图方法（EVG）',
            'basic_vg': '基本VG方法',
            'grid_astar': '栅格化A*方法'
        }
        
        for method_key, method_name in methods.items():
            if self.results.get(method_key):
                result = self.results[method_key]
                print(f"\n{method_name}:")
                print(f"  运行时间: {result['time']:.4f}秒")
                if 'nodes' in result:
                    print(f"  节点数: {result['nodes']}")
                if 'edges' in result:
                    print(f"  边数: {result['edges']}")
                if 'resolution' in result:
                    print(f"  分辨率: {result['resolution']}")
                print(f"  路径长度: {result['path_length']:.2f}m")
                print(f"  能量消耗: {result['total_energy']:.2f} J")
                print(f"  路径点数: {result['path_points']}")
            else:
                print(f"\n{method_name}: 未找到路径")
    
    def plot_comparison(self):
        """绘制三种方法的对比图"""
        fig = plt.figure(figsize=(20, 6))
        
        # 创建三个子图
        ax1 = fig.add_subplot(131, projection='3d')
        ax2 = fig.add_subplot(132, projection='3d')
        ax3 = fig.add_subplot(133, projection='3d')
        
        # 绘制障碍物
        plot_obstacles_3d(ax1, self.obstacles)
        plot_obstacles_3d(ax2, self.obstacles)
        plot_obstacles_3d(ax3, self.obstacles)
        
        # 绘制路径
        colors = {'evg': 'blue', 'basic_vg': 'orange', 'grid_astar': 'green'}
        labels = {'evg': '改进的可视图（EVG）', 'basic_vg': '基本VG', 'grid_astar': '栅格化A*'}
        axes = [ax1, ax2, ax3]
        method_keys = ['evg', 'basic_vg', 'grid_astar']
        
        for i, (method, color) in enumerate(colors.items()):
            ax = axes[i]
            if self.results.get(method) and self.results[method]['path']:
                path = self.results[method]['path']
                x_coords, y_coords, z_coords = zip(*path)
                ax.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
                
                # 添加结果信息到标题
                result = self.results[method]
                title = f"{labels[method]}\n"
                title += f"时间: {result['time']:.3f}s\n"
                title += f"长度: {result['path_length']:.1f}m\n"
                title += f"能量: {result['total_energy']:.0f} J"
                ax.set_title(title, fontsize=10)
            else:
                ax.set_title(f"{labels[method]}\n未找到路径", fontsize=10)
        
        # 设置子图标签和范围
        for ax in [ax1, ax2, ax3]:
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 绘制性能对比柱状图
        self.plot_performance_comparison()
    
    def plot_performance_comparison(self):
        """绘制性能对比柱状图 - 分成三张独立的图表"""
        colors = {'evg': 'blue', 'basic_vg': 'orange', 'grid_astar': 'green'}
        labels = {'evg': '改进的可视图（EVG）', 'basic_vg': '基本VG', 'grid_astar': '栅格化A*'}
        
        # 准备数据
        methods = ['evg', 'basic_vg', 'grid_astar']
        method_labels = [labels[method] for method in methods]
        method_colors = [colors[method] for method in methods]
        
        # 提取数据
        times = []
        path_lengths = []
        total_energies = []
        
        for method in methods:
            if self.results.get(method):
                times.append(self.results[method]['time'])
                path_lengths.append(self.results[method]['path_length'])
                total_energies.append(self.results[method]['total_energy'])
            else:
                times.append(0)
                path_lengths.append(0)
                total_energies.append(0)
        
        # 创建三个子图
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. 运行时间对比
        bars1 = ax1.bar(method_labels, times, color=method_colors, alpha=0.7)
        ax1.set_title('运行时间对比', fontsize=14, fontweight='bold')
        ax1.set_ylabel('时间 (秒)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, time_val in zip(bars1, times):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{time_val:.4f}s', ha='center', va='bottom', fontsize=10)
        
        # 2. 路径长度对比
        bars2 = ax2.bar(method_labels, path_lengths, color=method_colors, alpha=0.7)
        ax2.set_title('路径长度对比', fontsize=14, fontweight='bold')
        ax2.set_ylabel('长度 (米)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, length in zip(bars2, path_lengths):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{length:.1f}m', ha='center', va='bottom', fontsize=10)
        
        # 3. 能量消耗对比
        bars3 = ax3.bar(method_labels, total_energies, color=method_colors, alpha=0.7)
        ax3.set_title('能量消耗对比', fontsize=14, fontweight='bold')
        ax3.set_ylabel('能量 (J)', fontsize=12)
        ax3.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, energy in zip(bars3, total_energies):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{energy:.0f} J', ha='center', va='bottom', fontsize=10)
        
        # 设置x轴标签旋转
        for ax in [ax1, ax2, ax3]:
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename='result_comparison_results.txt'):
        """保存结果到文件"""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("三种路径规划方法对比实验结果\n")
            f.write("=" * 50 + "\n\n")
            
            methods = {
                'evg': '改进的可视图方法（EVG）',
                'basic_vg': '基本VG方法',
                'grid_astar': '栅格化A*方法'
            }
            
            for method_key, method_name in methods.items():
                f.write(f"{method_name}:\n")
                if self.results.get(method_key):
                    result = self.results[method_key]
                    f.write(f"  运行时间: {result['time']:.4f}秒\n")
                    if 'nodes' in result:
                        f.write(f"  节点数: {result['nodes']}\n")
                    if 'edges' in result:
                        f.write(f"  边数: {result['edges']}\n")
                    if 'resolution' in result:
                        f.write(f"  分辨率: {result['resolution']}\n")
                    f.write(f"  路径长度: {result['path_length']:.2f}m\n")
                    f.write(f"  能量消耗: {result['total_energy']:.2f} J\n")
                    f.write(f"  路径点数: {result['path_points']}\n")
                else:
                    f.write("  未找到路径\n")
                f.write("\n")
        
        print(f"结果已保存到 {filename}")

if __name__ == '__main__':
    # 创建对比实验对象
    comparison = ResultComparison('obstacles80.txt')
    
    # 运行对比实验（可以调整A*分辨率）
    comparison.run_comparison(astar_resolution=5.0)
    
    # 保存结果
    comparison.save_results()
