import numpy as np


def stage_1_subgoal_constraint1():
    """Approach the knife handle."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("knife handle")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = (1 + get_point_cloud("gripper approach")[2]) ** 2
    return position_cost + orientation_cost


def stage_2_subgoal_constraint1():
    """Lift the blade and orient it across the carrot."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("lift target")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.dot(get_point_cloud("blade normal"), get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost


def stage_3_subgoal_constraint1():
    """Center the upright blade over the carrot."""
    part = get_point_cloud("cutting edge")
    target = get_point_cloud("cut point") + [0, 0, 0.09]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.dot(get_point_cloud("blade normal"), get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost


def stage_4_subgoal_constraint1():
    """Lower the blade to the cut point."""
    part = get_point_cloud("cutting edge")
    target = get_point_cloud("cut point")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.dot(get_point_cloud("blade normal"), get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost
