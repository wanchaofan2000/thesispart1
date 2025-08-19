import numpy as np
import matplotlib.pyplot as plt
import heapq
import time
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from obstacles import load_obstacles_from_file
from choose_obs import choosing_obstacles, obstacle_expansion
from corner_plot import plot_obstacles_3d
from build_graph import build_evg_graph
from calculate_search import a_star_search_3d, calculate_cost
import os

class PathPlanningComparison:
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
        
        # 结果存储
        self.results = {}
    
    def method1_improved_evg(self):
        """方法1：改进的可视图方法"""
        print("运行方法1：改进的可视图方法...")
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
            
            self.results['improved_evg'] = {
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
            self.results['improved_evg'] = None
    
    def method2_grid_3d(self, resolution=10.0):
        """方法2：三维栅格化的A*搜索"""
        print(f"运行方法2：三维栅格化的A*搜索 (分辨率: {resolution})...")
        start_time = time.time()
        
        def is_in_obstacle(x, y, z, obstacles):
            for (x_min, y_min, z_min, x_max, y_max, z_max) in obstacles:
                if (x_min - self.expansion) <= x <= (x_max + self.expansion) and \
                   (y_min - self.expansion) <= y <= (y_max + self.expansion) and \
                   (z_min - self.expansion) <= z <= (z_max + self.expansion):
                    return True
            return False
        
        def heuristic(a, b):
            return np.sqrt((b[0] - a[0])**2 + (b[1] - a[1])**2 + (b[2] - a[2])**2)
        
        def get_neighbors(node, resolution):
            neighbors = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        neighbor = (
                            node[0] + dx * resolution,
                            node[1] + dy * resolution,
                            node[2] + dz * resolution
                        )
                        neighbors.append(neighbor)
            return neighbors
        
        # 确定搜索空间范围
        x_coords = [obs[0] for obs in self.obstacles_final] + [obs[3] for obs in self.obstacles_final] + [self.start[0], self.goal[0]]
        y_coords = [obs[1] for obs in self.obstacles_final] + [obs[4] for obs in self.obstacles_final] + [self.start[1], self.goal[1]]
        z_coords = [obs[2] for obs in self.obstacles_final] + [obs[5] for obs in self.obstacles_final] + [self.start[2], self.goal[2]]
        
        x_min, x_max = min(x_coords) - 50, max(x_coords) + 50
        y_min, y_max = min(y_coords) - 50, max(y_coords) + 50
        z_min, z_max = min(z_coords) - 10, max(z_coords) + 10
        
        # A*搜索
        open_set = []
        heapq.heappush(open_set, (0, self.start))
        came_from = {}
        g_score = {self.start: 0}
        f_score = {self.start: heuristic(self.start, self.goal)}
        closed_set = set()
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == self.goal:
                # 重建路径
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(self.start)
                path = path[::-1]
                
                end_time = time.time()
                elapsed_time = end_time - start_time
                
                # 计算路径成本
                total_cost = 0
                for i in range(len(path) - 1):
                    total_cost += calculate_cost(path[i], path[i + 1])
                
                # 计算路径长度
                path_length = 0
                for i in range(len(path) - 1):
                    path_length += np.linalg.norm(np.array(path[i + 1]) - np.array(path[i]))
                
                # 估算节点数和边数
                estimated_nodes = len(closed_set) + len(open_set)
                estimated_edges = estimated_nodes * 26  # 每个节点最多26个邻居
                
                self.results['grid_3d'] = {
                    'path': path,
                    'time': elapsed_time,
                    'nodes': estimated_nodes,
                    'edges': estimated_edges,
                    'path_length': path_length,
                    'total_cost': total_cost,
                    'path_points': len(path),
                    'resolution': resolution
                }
                print(f"  节点数: ~{estimated_nodes}, 边数: ~{estimated_edges}")
                print(f"  路径长度: {path_length:.2f}m, 总成本: {total_cost:.2f}")
                print(f"  运行时间: {elapsed_time:.4f}秒")
                return
            
            closed_set.add(current)
            
            for neighbor in get_neighbors(current, resolution):
                if neighbor in closed_set:
                    continue
                
                if is_in_obstacle(neighbor[0], neighbor[1], neighbor[2], self.obstacles_final):
                    continue
                
                tentative_g_score = g_score[current] + np.sqrt(sum((d * resolution) ** 2 for d in (neighbor[0] - current[0], neighbor[1] - current[1], neighbor[2] - current[2])))
                
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + heuristic(neighbor, self.goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        print("  未找到路径")
        self.results['grid_3d'] = None
    
    def method3_basic_vg(self):
        """方法3：基本的VG图建图和搜索"""
        print("运行方法3：基本的VG图建图和搜索...")
        start_time = time.time()
        
        def line_of_sight(p1, p2, obstacles):
            """检查两点之间是否有视线"""
            p1 = np.array(p1)
            p2 = np.array(p2)
            direction = p2 - p1
            distance = np.linalg.norm(direction)
            
            if distance == 0:
                return True
            
            direction = direction / distance
            
            # 检查线段是否与任何障碍物相交
            for obs in obstacles:
                x_min, y_min, z_min, x_max, y_max, z_max = obs
                x_min -= self.expansion
                y_min -= self.expansion
                x_max += self.expansion
                y_max += self.expansion
                
                # 简化的AABB相交检测
                if (x_min <= p1[0] <= x_max and y_min <= p1[1] <= y_max and z_min <= p1[2] <= z_max) or \
                   (x_min <= p2[0] <= x_max and y_min <= p2[1] <= y_max and z_min <= p2[2] <= z_max):
                    return False
                
                # 检查线段是否穿过障碍物
                t_values = []
                if abs(direction[0]) > 1e-6:
                    t_values.extend([(x_min - p1[0]) / direction[0], (x_max - p1[0]) / direction[0]])
                if abs(direction[1]) > 1e-6:
                    t_values.extend([(y_min - p1[1]) / direction[1], (y_max - p1[1]) / direction[1]])
                if abs(direction[2]) > 1e-6:
                    t_values.extend([(z_min - p1[2]) / direction[2], (z_max - p1[2]) / direction[2]])
                
                for t in t_values:
                    if 0 <= t <= distance:
                        intersection = p1 + t * direction
                        if (x_min <= intersection[0] <= x_max and 
                            y_min <= intersection[1] <= y_max and 
                            z_min <= intersection[2] <= z_max):
                            return False
            
            return True
        
        # 生成节点（障碍物角点）
        nodes = set()
        edges = {}
        
        # 添加起点和终点
        nodes.add(self.start)
        nodes.add(self.goal)
        edges[self.start] = []
        edges[self.goal] = []
        
        # 添加障碍物角点
        for obs in self.obstacles_final:
            x_min, y_min, z_min, x_max, y_max, z_max = obs
            corners = [
                (x_min - self.expansion, y_min - self.expansion, z_min - self.expansion),
                (x_max + self.expansion, y_min - self.expansion, z_min - self.expansion),
                (x_min - self.expansion, y_max + self.expansion, z_min - self.expansion),
                (x_max + self.expansion, y_max + self.expansion, z_min - self.expansion),
                (x_min - self.expansion, y_min - self.expansion, z_max + self.expansion),
                (x_max + self.expansion, y_min - self.expansion, z_max + self.expansion),
                (x_min - self.expansion, y_max + self.expansion, z_max + self.expansion),
                (x_max + self.expansion, y_max + self.expansion, z_max + self.expansion)
            ]
            
            for corner in corners:
                nodes.add(corner)
                if corner not in edges:
                    edges[corner] = []
        
        # 生成边（视线连接）
        node_list = list(nodes)
        for i, node1 in enumerate(node_list):
            for j, node2 in enumerate(node_list[i+1:], i+1):
                if line_of_sight(node1, node2, self.obstacles_final):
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
    
    def run_all_methods(self):
        """运行所有方法"""
        print("=" * 60)
        print("无人机路径规划方法对比实验")
        print("=" * 60)
        
        # 运行三种方法
        self.method1_improved_evg()
        print()
        
        self.method2_grid_3d(resolution=20.0)  # 使用20m的分辨率
        print()
        
        self.method3_basic_vg()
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
            'improved_evg': '改进的可视图方法',
            'grid_3d': '三维栅格化A*',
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
        fig = plt.figure(figsize=(15, 10))
        
        # 创建子图
        ax1 = fig.add_subplot(221, projection='3d')
        ax2 = fig.add_subplot(222, projection='3d')
        ax3 = fig.add_subplot(223, projection='3d')
        ax4 = fig.add_subplot(224)
        
        # 绘制障碍物
        plot_obstacles_3d(ax1, self.obstacles_final)
        plot_obstacles_3d(ax2, self.obstacles_final)
        plot_obstacles_3d(ax3, self.obstacles_final)
        
        # 绘制路径
        colors = {'improved_evg': 'blue', 'grid_3d': 'green', 'basic_vg': 'red'}
        labels = {'improved_evg': '改进的可视图', 'grid_3d': '三维栅格化', 'basic_vg': '基本VG'}
        
        for method, color in colors.items():
            if self.results.get(method) and self.results[method]['path']:
                path = self.results[method]['path']
                x_coords, y_coords, z_coords = zip(*path)
                
                if method == 'improved_evg':
                    ax1.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
                elif method == 'grid_3d':
                    ax2.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
                elif method == 'basic_vg':
                    ax3.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, label=labels[method])
        
        # 设置子图标题和标签
        ax1.set_title('改进的可视图方法', fontsize=12)
        ax2.set_title('三维栅格化A*', fontsize=12)
        ax3.set_title('基本VG方法', fontsize=12)
        
        for ax in [ax1, ax2, ax3]:
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.legend()
        
        # 绘制性能对比柱状图
        metrics = ['time', 'nodes', 'edges', 'path_length', 'total_cost']
        metric_labels = ['运行时间(s)', '节点数', '边数', '路径长度(m)', '总成本']
        
        x = np.arange(len(metrics))
        width = 0.25
        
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
                
                ax4.bar(x + i * width, values, width, label=labels[method], color=color, alpha=0.7)
        
        ax4.set_xlabel('性能指标')
        ax4.set_ylabel('数值')
        ax4.set_title('性能对比')
        ax4.set_xticks(x + width)
        ax4.set_xticklabels(metric_labels, rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename='comparison_results.txt'):
        """保存结果到文件"""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("无人机路径规划方法对比实验结果\n")
            f.write("=" * 50 + "\n\n")
            
            methods = {
                'improved_evg': '改进的可视图方法',
                'grid_3d': '三维栅格化A*',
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
    # 创建对比实验对象
    comparison = PathPlanningComparison('obstacles40.txt')
    
    # 运行所有方法
    comparison.run_all_methods()
    
    # 保存结果
    comparison.save_results()
