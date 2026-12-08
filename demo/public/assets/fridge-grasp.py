import numpy as np


def principal_direction(points, *, normal=False):
    """Smallest eigenvector for a plane, largest for an axis."""
    _, vectors = np.linalg.eigh(np.cov(points.T))
    return vectors[:, 0 if normal else -1]


def stage_1_subgoal_constraint1():
    return grasp("the handle of the fridge")


def stage_1_subgoal_constraint2():
    """Approach parallel to the fridge door normal."""
    approach = principal_direction(get_point_cloud("the gripper approach of the robot", -1))
    door = get_point_cloud("the door of the fridge", -1)
    normal = principal_direction(door, normal=True)
    return 5.0 * (1.0 - np.clip(abs(np.dot(approach, normal)), 0.0, 1.0))


def stage_1_subgoal_constraint3():
    """Finger opening and closing direction perpendicular to the handle axis."""
    binormal = principal_direction(get_point_cloud("the gripper binormal of the robot", -1))
    handle = get_point_cloud("the handle of the fridge", -1)
    axis = principal_direction(handle)
    return 5.0 * abs(np.dot(binormal, axis))
