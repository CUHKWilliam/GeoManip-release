"""Use aligned MuJoCo instance masks for the cached Meta-World demonstration."""

import numpy as np
from mujoco_py import const

import utils
from geomanip.geometry import process_point_cloud, read_part_cloud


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



def part_owner(description):
    part = description.rsplit(" of ", 1)[-1].removeprefix("the ")
    # The visible handle and the ring are meshes of the same movable body.
    if part in ("green handle", "green object", "round ring"):
        return "assembly peg"
    return part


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
    if part == "basketball":
        # Segmentation IDs for the small outer mesh can include stray depth
        # samples far from the rendered ball. Keep samples inside its mesh bounds.
        mask = np.zeros_like(mask)
        for geom_id in ids:
            pixels = (segmentation[..., 0] == const.OBJ_GEOM) & (segmentation[..., 1] == geom_id)
            distance = np.linalg.norm(points[pixels] - env.data.geom_xpos[geom_id], axis=1)
            mask[pixels] = distance <= model.geom_rbound[geom_id]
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


def get_point_cloud(obj_description, timestamp=-1):
    return read_part_cloud(utils.ENV, obj_description, timestamp)
