import networkx as nx
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point, Polygon

def is_visible(p1, p2, obstacles):
    """判断两点之间是否可见"""
    line = LineString([p1, p2])
    for obstacle in obstacles:
        if line.intersects(obstacle):
            return False
    return True

def find_transition_vertices(point, obstacles):
    """找到从某点出发可到达的过渡顶点"""
    transition_vertices = set()
    for obstacle in obstacles:
        for vertex in obstacle.exterior.coords:
            vertex_point = Point(vertex)
            if is_visible(point, vertex_point, obstacles):
                transition_vertices.add(vertex_point)
    return transition_vertices

def construct_evg(start, end, obstacles):
    """构建基本能见度图（EVG）"""
    G = nx.Graph()
    G.add_node(start)
    G.add_node(end)
    
    current_frontier = {start}
    
    while current_frontier:
        next_frontier = set()
        for node in current_frontier:
            if is_visible(node, end, obstacles):
                G.add_edge(node, end)
            else:
                transition_vertices = find_transition_vertices(node, obstacles)
                for vertex in transition_vertices:
                    if vertex not in G:
                        G.add_node(vertex)
                    G.add_edge(node, vertex)
                    next_frontier.add(vertex)
        current_frontier = next_frontier
    
    return G

# 示例代码
# 定义起点、终点和障碍物
start = Point(0, 0)
end = Point(10, 10)
obstacles = [
    Polygon([(3, 3), (3, 7), (7, 7), (7, 3)]),
    Polygon([(1, 8), (1, 9), (2, 9), (2, 8)]),
]

# 构建EVG
G = construct_evg(start, end, obstacles)

# 绘制图
pos = {node: (node.x, node.y) for node in G.nodes()}
nx.draw(G, pos, with_labels=True, node_size=300, node_color="skyblue", font_size=8, font_weight="bold")
plt.show()
