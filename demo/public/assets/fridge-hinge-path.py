import numpy as np


def stage_3_path_constraint1():
    """Preserve the distance from the handle center to the hinge axis."""
    hinge = get_point_cloud("the hinge of the door", -2)
    origin = hinge.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(hinge.T))
    axis = vectors[:, -1]
    original_center = get_point_cloud("the handle of the fridge", -2).mean(axis=0)
    candidate_center = get_point_cloud("the handle of the fridge", -1).mean(axis=0)

    def radius(center):
        displacement = center - origin
        return np.linalg.norm(displacement - np.dot(displacement, axis) * axis)

    return abs(radius(candidate_center) - radius(original_center))
