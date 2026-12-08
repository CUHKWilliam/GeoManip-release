import numpy as np


def stage_1_subgoal_constraint1():
    """Center the gripper over the pen."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("pen grasp")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = (1 + get_point_cloud("gripper approach")[2]) ** 2
    return position_cost + orientation_cost


def stage_2_subgoal_constraint1():
    """Lift until the pen axis is perpendicular to the cup opening."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("lift target")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    pen_axis = get_point_cloud("pen axis")
    opening_normal = get_point_cloud("cup normal")
    # The pen axis must be perpendicular to the cup-opening plane.
    perpendicularity_cost = np.linalg.norm(pen_axis - opening_normal) ** 2
    return position_cost + perpendicularity_cost


def stage_3_subgoal_constraint1():
    """Center the tip above the cup while keeping the pen perpendicular."""
    part = get_point_cloud("pen tip")
    target = get_point_cloud("cup opening") + [0, 0, 0.06]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    pen_axis = get_point_cloud("pen axis")
    opening_normal = get_point_cloud("cup normal")
    # The pen axis must be perpendicular to the cup-opening plane.
    perpendicularity_cost = np.linalg.norm(pen_axis - opening_normal) ** 2
    return position_cost + perpendicularity_cost


def stage_4_subgoal_constraint1():
    """Insert along the cup normal while keeping the pen perpendicular."""
    part = get_point_cloud("pen tip")
    target = get_point_cloud("cup opening") + [0, 0, -0.1]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    pen_axis = get_point_cloud("pen axis")
    opening_normal = get_point_cloud("cup normal")
    # The pen axis must be perpendicular to the cup-opening plane.
    perpendicularity_cost = np.linalg.norm(pen_axis - opening_normal) ** 2
    return position_cost + perpendicularity_cost
