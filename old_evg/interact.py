'''
    本文件实现了判断线段与长方体是否相交的函数line_intersects_box
'''
import numpy as np

def line_intersects_box(p1, p2, obstacles):
    P1, P2 = np.array(p1), np.array(p2)
    d = P2 - P1
    
    box_normals = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1])
    ]
    
    axes = [d] + box_normals + [np.cross(d, n) for n in box_normals]
    
    for obstacle in obstacles:
        box_min = np.array(obstacle[:3]) - (obstacle[6]-0.01)
        box_max = np.array(obstacle[3:6]) + (obstacle[6] - 0.01)
        box_vertices = get_box_vertices(box_min, box_max)
        
        if all(projection_overlaps(P1, P2, box_vertices, axis) for axis in axes):
            return True
    
    return False

def get_box_vertices(box_min, box_max):
    box_vertices = [
        [box_min[0], box_min[1], box_min[2]],
        [box_min[0], box_min[1], box_max[2]],
        [box_min[0], box_max[1], box_min[2]],
        [box_min[0], box_max[1], box_max[2]],
        [box_max[0], box_min[1], box_min[2]],
        [box_max[0], box_min[1], box_max[2]],
        [box_max[0], box_max[1], box_min[2]],
        [box_max[0], box_max[1], box_max[2]]
    ]
    return np.array(box_vertices)

def projection_overlaps(P1, P2, box_vertices, axis):
    axis = axis / np.linalg.norm(axis)
    
    line_proj = [np.dot(P1, axis), np.dot(P2, axis)]
    box_proj = [np.dot(vertex, axis) for vertex in box_vertices]
    
    line_min, line_max = min(line_proj), max(line_proj)
    box_min, box_max = min(box_proj), max(box_proj)
    
    return not (line_max < box_min or box_max < line_min)

# 示例输入
if __name__ == '__main__':
    start,goal = [1, 1, 1], [4, 4, 4]
    obstacles = [
    (55, 20, 0, 70, 40, 40, 2),
    (14, 14, 0, 34, 34, 40, 2),
    ]
    intersecting = line_intersects_box(start, goal, obstacles)
    print("线段是否与任意一个长方体相交:", intersecting)


