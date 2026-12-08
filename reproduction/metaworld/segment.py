"""Use aligned MuJoCo instance masks for the cached Meta-World demonstration."""

import numpy as np
from mujoco_py import const


# Each geometry comes from the corresponding released Meta-World XML asset.
PART_GEOMETRY = {
    "red button": "btnGeom",
    "button": "btnGeom",
    "red handle": "handle_press_grip",
    "basketball": "basketballouter",
    "basketball hoop": "hoop",
    "red hoop": "hoop",
    "hoop": "hoop",
    "table": None,
    "blue cube": "objGeom",
    "shelf": "shelf",
    "round ring": "assembly_peg_ring",
    "green handle": "WrenchHandle",
    "green object": "WrenchHandle",
    "red stick": None,
}


def simulator_mask(env, description, segmentation, points):
    part = description.rsplit(" of ", 1)[-1].removeprefix("the ")
    name = PART_GEOMETRY[part]
    model = env.model
    if name is None:
        body = "tablelink" if part == "table" else "peg"
        ids = np.flatnonzero(model.geom_bodyid == model.body_name2id(body))
    elif name in model.geom_names:
        ids = [model.geom_name2id(name)]
    else:
        ids = np.flatnonzero(
            (model.geom_type == const.GEOM_MESH)
            & (model.geom_dataid == model.mesh_name2id(name))
        )

    mask = (segmentation[..., 0] == const.OBJ_GEOM) & np.isin(
        segmentation[..., 1], ids
    )
    if part == "table":
        height = env.data.get_body_xpos("tablelink")[2]
        mask &= np.abs(points[..., 2] - height) < 0.015
    if part == "shelf":
        # The source XML uses one mesh for the shelves. Select the upward-facing
        # middle surface around its released task height.
        height = env.data.get_body_xpos("shelf")[2]
        mask &= np.abs(points[..., 2] - (height + 0.26)) < 0.035
    if not mask.any():
        raise ValueError(f"No visible geometry for {description!r} in {env.camera}")
    return mask


def process_point_cloud(pc):
    pc = pc[np.logical_not(np.isnan(pc).any(-1))]
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(pc)
    # pc = np.asarray(pcd.remove_radius_outlier(nb_points=5, radius=0.02)[0].points)
    return pc


def get_point_cloud(obj_description, timestamp=-1):
    import utils as utils
    if utils.ENV.part_to_pts_dict_simulation is not None:
        part_to_pts_dict = utils.ENV.part_to_pts_dict_simulation.copy()
    else:
        part_to_pts_dict = utils.ENV.part_to_pts_dict.copy()
    if abs(timestamp) > len(part_to_pts_dict):
        pc = part_to_pts_dict[-1][obj_description]
    else:
        pc = part_to_pts_dict[timestamp][obj_description]
    return pc
