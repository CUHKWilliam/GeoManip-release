"""Part geometry shared by perception, planning, and simulator adapters."""

import numpy as np


def process_point_cloud(points):
    """Drop samples without valid depth."""
    return points[~np.isnan(points).any(axis=-1)]


def read_part_cloud(environment, name, timestamp=-1):
    """Read a named part from live history or the active candidate pose."""
    history = environment.part_to_pts_dict_simulation
    if history is None:
        history = environment.part_to_pts_dict
    if abs(timestamp) > len(history):
        timestamp = -1
    return history[timestamp][name]


def get_collision_cost(part_to_pts_dict_3d, moving_part_names, occlusion_func, cropped=True):
    """Evaluate the scene cost on points belonging to the moving parts."""
    points = np.concatenate([part_to_pts_dict_3d[-1][name] for name in moving_part_names], axis=0)
    return occlusion_func(points, cropped=cropped).sum()
