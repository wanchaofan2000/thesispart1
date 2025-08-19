import numpy as np
import matplotlib.pyplot as plt
import time
import heapq
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from obstacles import load_obstacles_from_file
from choose_obs import choosing_obstacles, obstacle_expansion
from corner_plot import plot_obstacles_3d
from build_graph import build_evg_graph
from calculate_search import a_star_search_3d, calculate_cost
import os

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class VGComparison:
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
            # 计算路径成本
            total_cost = 0
            for i in range(len(path) - 1):
                total_cost += calculate_cost(path[i], path[i + 1])
            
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
                'total_cost': total_cost,
                'path_points': len(path)
            }
            print(f"  节点数: {len(nodes)}, 边数: {sum(len(v) for v in edges.values())}")
            print(f"  路径长度: {path_length:.2f}m, 总成本: {total_cost:.2f}")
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
            # 计算路径成本
            total_cost = 0
            for i in range(len(path) - 1):
                total_cost += calculate_cost(path[i], path[i + 1])
            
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
                'total_cost': total_cost,
                'path_points': len(path)
            }
            print(f"  节点数: {len(nodes)}, 边数: {sum(len(v) for v in edges.values())}")
            print(f"  路径长度: {path_length:.2f}m, 总成本: {total_cost:.2f}")
            print(f"  运行时间: {elapsed_time:.4f}秒")
        else:
            print("  未找到路径")
            self.results['basic_vg'] = None
    
    def run_comparison(self):
        """运行对比实验"""
        print("=" * 60)
        print("VG图路径规划方法对比实验")
        print("=" * 60)
        
        # 运行两种方法
        self.improved_evg()
        print()
        
        self.basic_vg()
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
            'basic_vg': '基本VG方法'
        }
        
        for method_key, method_name in methods.items():
            if self.results.get(method_key):
                result = self.results[method_key]
                print(f"\n{method_name}:")
                print(f"  运行时间: {result['time']:.4f}秒")
                print(f"  节点数: {result['nodes']}")
                print(f"  边数: {result['edges']}")
                print(f"  路径长度: {result['path_length']:.2f}m")
                print(f"  总成本: {result['total_cost']:.2f}")
                print(f"  路径点数: {result['path_points']}")
            else:
                print(f"\n{method_name}: 未找到路径")
    
    def plot_comparison(self):
        """绘制对比图"""
        fig = plt.figure(figsize=(15, 6))
        
        # 创建子图
        ax1 = fig.add_subplot(121, projection='3d')
        ax2 = fig.add_subplot(122, projection='3d')
        
        # 绘制障碍物
        plot_obstacles_3d(ax1, self.obstacles)
        plot_obstacles_3d(ax2, self.obstacles)
        
        # 绘制路径
        colors = {'evg': 'blue', 'basic_vg': 'red'}
        labels = {'evg': '改进的可视图（EVG）', 'basic_vg': '基本VG'}
        
        for method, color in colors.items():
            if self.results.get(method) and self.results[method]['path']:
                path = self.results[method]['path']
                x_coords, y_coords, z_coords = zip(*path)
                
                if method == 'evg':
                    ax1.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
                elif method == 'basic_vg':
                    ax2.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
        
        # 设置子图标题和标签
        ax1.set_title('改进的可视图方法（EVG）', fontsize=12)
        ax2.set_title('基本VG方法', fontsize=12)
        
        for ax in [ax1, ax2]:
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 绘制性能对比柱状图
        self.plot_performance_comparison()
    
    def plot_performance_comparison(self):
        """绘制性能对比柱状图"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        metrics = ['time', 'nodes', 'edges', 'path_length', 'total_cost']
        metric_labels = ['运行时间(s)', '节点数', '边数', '路径长度(m)', '总成本']
        
        x = np.arange(len(metrics))
        width = 0.35
        
        colors = {'evg': 'blue', 'basic_vg': 'red'}
        labels = {'evg': '改进的可视图（EVG）', 'basic_vg': '基本VG'}
        
        for i, (method, color) in enumerate(colors.items()):
            if self.results.get(method):
                values = []
                for metric in metrics:
                    if metric == 'time':
                        values.append(self.results[method][metric])
                    elif metric in ['nodes', 'edges']:
                        values.append(self.results[method][metric] / 1000)  # 除以1000便于显示
                    else:
                        values.append(self.results[method][metric])
                
                ax.bar(x + i * width, values, width, label=labels[method], color=color, alpha=0.7)
        
        ax.set_xlabel('性能指标')
        ax.set_ylabel('数值')
        ax.set_title('VG图方法性能对比')
        ax.set_xticks(x + width/2)
        ax.set_xticklabels(metric_labels, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename='vg_comparison_results.txt'):
        """保存结果到文件"""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("VG图路径规划方法对比实验结果\n")
            f.write("=" * 50 + "\n\n")
            
            methods = {
                'evg': '改进的可视图方法（EVG）',
                'basic_vg': '基本VG方法'
            }
            
            for method_key, method_name in methods.items():
                f.write(f"{method_name}:\n")
                if self.results.get(method_key):
                    result = self.results[method_key]
                    f.write(f"  运行时间: {result['time']:.4f}秒\n")
                    f.write(f"  节点数: {result['nodes']}\n")
                    f.write(f"  边数: {result['edges']}\n")
                    f.write(f"  路径长度: {result['path_length']:.2f}m\n")
                    f.write(f"  总成本: {result['total_cost']:.2f}\n")
                    f.write(f"  路径点数: {result['path_points']}\n")
                else:
                    f.write("  未找到路径\n")
                f.write("\n")
        
        print(f"结果已保存到 {filename}")

if __name__ == '__main__':
    # 创建VG对比实验对象
    comparison = VGComparison('obstacles40.txt')
    
    # 运行对比实验
    comparison.run_comparison()
    
    # 保存结果
    comparison.save_results()
