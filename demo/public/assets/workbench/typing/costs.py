import numpy as np


def stage_1_subgoal_constraint1():
    """Orient the closed gripper tip above H."""
    part = get_point_cloud("gripper tip")
    target = get_point_cloud("H key") + [0, 0, 0.09]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2
    return position_cost + orientation_cost


def stage_2_subgoal_constraint1():
    """Press H from above."""
    part = get_point_cloud("gripper tip")
    target = get_point_cloud("H key") + [0, 0, -0.002]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2
    return position_cost + orientation_cost


def stage_3_subgoal_constraint1():
    """Lift from H before translating."""
    part = get_point_cloud("gripper tip")
    target = get_point_cloud("H key") + [0, 0, 0.09]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2
    return position_cost + orientation_cost


def stage_3_subgoal_constraint2():
    """Move above I at clearance."""
    part = get_point_cloud("gripper tip")
    target = get_point_cloud("I key") + [0, 0, 0.09]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2
    return position_cost + orientation_cost


def stage_4_subgoal_constraint1():
    """Press I from above."""
    part = get_point_cloud("gripper tip")
    target = get_point_cloud("I key") + [0, 0, -0.002]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2
    return position_cost + orientation_cost
