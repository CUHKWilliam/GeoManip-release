import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from geomanip.geometry import get_collision_cost, process_point_cloud, read_part_cloud
from geomanip.programs import load_stage_constraints, write_generated_constraints


class StageProgramTest(unittest.TestCase):
    def test_generated_program_keeps_all_branches_and_loads_target_cost(self):
        generated = """Here are the stage costs.
```python
def stage_1_subgoal_constraint1():
    points = get_point_cloud('pen tip')
    if not len(points):
        return 1.0
    return float(points[0, 2])

def stage_1_target_constraint1():
    return 0.25
```
"""
        with tempfile.TemporaryDirectory() as directory:
            info = write_generated_constraints(generated, directory)
            poses = {"pen tip": np.array([[0.0, 0.0, 0.2]])}
            costs, sources = load_stage_constraints(
                directory, info["num_stage"], {"get_point_cloud": poses.__getitem__}, include_target=True
            )
            self.assertEqual(info["object_to_segment"][0], "pen tip")
            self.assertEqual([cost() for cost in costs[1]["subgoal"]], [0.2, 0.25])
            self.assertEqual(costs[1]["path"], [])
            self.assertIn("return float(points[0, 2])", sources[1]["subgoal"])
            self.assertTrue(Path(directory, "stage_1_target_constraints.txt").is_file())

    def test_candidate_and_observation_history_keep_the_same_timestamp_behavior(self):
        observed = {"handle": np.array([[0.0, 0.0, 0.2]])}
        pose = {"handle": np.array([[0.0, 0.0, 0.5]])}
        env = SimpleNamespace(part_to_pts_dict=[observed], part_to_pts_dict_simulation=[observed, pose])
        np.testing.assert_array_equal(read_part_cloud(env, "handle", -1), pose["handle"])
        np.testing.assert_array_equal(read_part_cloud(env, "handle", -2), observed["handle"])
        env.part_to_pts_dict_simulation = None
        np.testing.assert_array_equal(read_part_cloud(env, "handle", -2), observed["handle"])

    def test_shared_geometry_evaluates_only_the_moving_points(self):
        parts = {"moving": np.array([[0.0, 0.0, 0.4]]), "fixed": np.array([[5.0, 0.0, 1.0]])}

        def occlusion(points, cropped):
            self.assertTrue(cropped)
            return points[:, 2]

        self.assertEqual(get_collision_cost([parts], ["moving"], occlusion), 0.4)
        points = np.array([[0.0, 0.0, np.nan], [1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(process_point_cloud(points), [[1.0, 2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
