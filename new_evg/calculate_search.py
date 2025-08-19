import numpy as np
import heapq

def calculate_cost(node1, node2, load=0.0, vel=12.0, k1=1.0, k2=1.0,
                   *,
                   base_mass=50.0,          # 机体自重 (kg)
                   rho=1.225,               # 空气密度 (kg/m^3)
                   c_air=0.3,               # 机身等效阻力系数 CD
                   body_len=1.59, body_wid=1.90,   # 机体参考尺寸，用于平面面积
                   rotor_radius=0.3,        # 单桨半径 (m)
                   n_rotors=4,              # 旋翼数
                   n_blades=2,              # 单桨叶片数（用于盘面实度）
                   c_bar=0.10,              # 叶片平均弦长 (m)
                   kappa=1.15               # 诱导功率放大系数
                   ):
    """
    中速巡航（~10–15 m/s）场景；忽略 profile power，仅计算：
      P_total = kappa*w*T + 0.5*rho*CD_A*v^3 + W*v*sin(theta)
    返回：k1*energy + k2*distance 作为 A* 边代价
    """
    # --- 距离/时间/爬升角 ---
    p1 = np.asarray(node1, dtype=float)
    p2 = np.asarray(node2, dtype=float)
    dvec = p2 - p1
    distance = float(np.linalg.norm(dvec))
    if distance == 0.0:
        return 0.0
    v = float(vel)
    time = distance / v
    vz = np.clip(dvec[2] / distance, -1.0, 1.0)
    theta = np.arcsin(vz)

    # --- 重量 ---
    m = float(base_mass + load)
    W = m * 9.81

    # --- 等效 CD*A 与机身阻力（力） ---
    body_planform = body_len * body_wid
    disk_area_each = np.pi * rotor_radius**2
    area_total = body_planform + n_rotors * disk_area_each   # 与你原代码一致
    CD_A = c_air * area_total
    D_body = 0.5 * rho * CD_A * v**2                         # 力 (N)

    # --- 推力配平（Kirchstein 式(20)；只在“力域”组合） ---
    T = np.sqrt(W**2 + D_body**2 + (rho * CD_A * v**2) * W * np.sin(theta))

    # --- 下洗速度 w（联立方程，固定点迭代） ---
    # tan(alpha) = D_body / (W * cosθ)
    cos_theta = np.cos(theta)
    if abs(cos_theta) < 1e-8:
        cos_theta = 1e-8 * np.sign(cos_theta if cos_theta != 0 else 1.0)
    alpha = np.arctan2(D_body, W * cos_theta)

    # 盘面实度 σ = N_blades * c_bar / (π R)
    sigma = n_blades * c_bar / (np.pi * rotor_radius)

    def solve_w(T_val, v_val, alpha_val, n_rot, rho_val, sigma_val, iters=60, tol=1e-6):
        w_val = 0.0
        for _ in range(iters):
            rhs = (T_val / (2.0 * n_rot * rho_val * sigma_val)) * np.sqrt(
                (v_val * np.cos(alpha_val))**2 + (v_val * np.sin(alpha_val) + w_val)**2
            )
            if abs(rhs - w_val) < tol:
                w_val = rhs
                break
            w_val = rhs
        return max(w_val, 0.0)

    w = solve_w(T, v, alpha, n_rotors, rho, sigma)

    # --- 分量功率（不计 profile、不计电子、不计效率） ---
    P_lift  = kappa * w * T                   # 诱导功率
    P_air   = 0.5 * rho * CD_A * v**3         # 寄生阻力功率
    P_climb = W * v * np.sin(theta)           # 爬升功率（下降为负）

    P_total = P_lift + P_air + P_climb
    energy = P_total * time

    # --- A* 代价：能量项 + 距离正则 ---
    return k1 * energy + k2 * distance


def heuristic_3d(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    dz = abs(a[2] - b[2])

    return np.sqrt(dx**2 + dy**2 + dz**2)


def a_star_search_3d(start, goal, nodes, edges):
    open_heap = []
    heapq.heappush(open_heap, (calculate_cost(start, goal), start))
    came_from = {}
    cost_so_far = {start: 0}

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        for neighbor, cost in edges[current]:
            new_cost = cost_so_far[current] + cost
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + calculate_cost(neighbor, goal)
                heapq.heappush(open_heap, (priority, neighbor))
                came_from[neighbor] = current

    return None


if __name__ == '__main__':
    node1 = (0, 0, 0)
    node2 = (10, 10, 10)
    print("Cost between node1 and node2:", calculate_cost(node1, node2))
    print("Heuristic between node1 and node2:", heuristic_3d(node1, node2))