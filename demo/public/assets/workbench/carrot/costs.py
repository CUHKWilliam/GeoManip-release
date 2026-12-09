import numpy as np


def stage_1_subgoal_constraint1():
    """Approach across the knife handle."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("knife handle")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2 + np.linalg.norm(get_point_cloud("blade axis") - [1, 0, 0]) ** 2
    return position_cost + orientation_cost


def stage_2_subgoal_constraint1():
    """Lift the knife straight up at the grasp orientation."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("lift target")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2 + np.linalg.norm(get_point_cloud("blade axis") - [1, 0, 0]) ** 2
    return position_cost + orientation_cost


def stage_2_subgoal_constraint2():
    """Turn the raised blade upright while lifting to clearance."""
    part = get_point_cloud("gripper center")
    target = get_point_cloud("lift target") + [0, 0, 0.05]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.linalg.norm(get_point_cloud("blade cutting direction") + get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost


def stage_3_subgoal_constraint1():
    """Center the upright blade over the carrot."""
    part = get_point_cloud("cutting edge")
    target = get_point_cloud("cut point") + [0, 0, 0.09]
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.linalg.norm(get_point_cloud("blade cutting direction") + get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost


def stage_4_subgoal_constraint1():
    """Keep the cutting edge down at the cut point."""
    part = get_point_cloud("cutting edge")
    target = get_point_cloud("cut point")
    position_cost = 100 * np.linalg.norm(part - target) ** 2
    orientation_cost = np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2 + np.linalg.norm(get_point_cloud("blade cutting direction") + get_point_cloud("table normal")) ** 2
    return position_cost + orientation_cost
