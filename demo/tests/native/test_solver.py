"""Regression tests for the shipped constraint programs and numerical adapters."""

import json
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "public/assets"
sys.path.insert(0, str(ROOT / "src/python"))
from cost_runtime import evaluate
from subgoal_solver import solve_workbench_goal
from waypoint_solver import configure_waypoint_solver


def load(name):
    return json.loads((ASSETS / name).read_text())


def call(function, payload):
    return json.loads(function(json.dumps(payload), None))


class WorkbenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solve_path = staticmethod(configure_waypoint_solver((ASSETS / "fridge/path-source.json").read_text()))

    def check_path(self, payload):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Gimbal lock detected")
            result = call(self.solve_path, payload)
        self.assertTrue(result["accepted"])
        points = np.asarray(result["solution"])
        self.assertGreater(len(points), 1)
        self.assertTrue(np.isfinite(points).all())
        self.assertEqual(points.shape[1], 8)
        np.testing.assert_allclose(points[0, :3], payload["start"][:3], atol=1e-6)
        if "goal" in payload:
            np.testing.assert_allclose(points[-1, :3], payload["goal"][:3], atol=1e-6)
        return result

    def test_fridge_hinge_and_waypoints(self):
        functions = load("omni-source.json")
        data = load("fridge/sam/candidates.json")
        mask = call(evaluate, {"type": "mask", "source": functions["hinge_mask"]["source"],
                               "width": 480, "height": 480, "runs": data["hingeDoorRuns"]})
        self.assertEqual(mask["pixels"], 242)
        path_source = (ASSETS / "fridge-hinge-path.py").read_text()
        approach = self.check_path({"type": "fridge-path", "stage": "approach",
            "candidate": {"center": [.07, 0, 0], "approach": [-1, 0, 0], "binormal": [0, 1, 0]},
            "start": [.57, .28, .55, 0, 0, 0, 1], "pathSource": path_source})
        start = approach["solution"][-1][:7]
        for target in (45, 55, 60, 65, 70):
            with self.subTest(angle=target):
                opening = self.check_path({"type": "fridge-path", "stage": "open", "stageNumber": 3,
                                           "start": start, "angle": target, "pathSource": path_source})
                end = opening["solution"][-1]
                angle = np.degrees(np.arctan2(end[1], end[0]) - np.arctan2(start[1], start[0]))
                self.assertAlmostEqual(angle, target, places=4)
                self.assertLess(opening["maxError"], .005)

    def test_omni_reconstructed_tasks(self):
        for name in ("pen", "typing", "carrot"):
            with self.subTest(task=name):
                case = load(f"workbench/{name}/costs.json")
                fixture = case["fixture"]
                start = fixture["start"]
                for number, stage in enumerate(case["costs"], start=1):
                    for program in stage:
                        result = call(solve_workbench_goal, {"platform": "omni", "fixture": fixture,
                                                           "start": start, "program": program})
                        self.assertLess(result["value"], .001)
                        plan = self.check_path({"type": "workbench-path", "stage": "workbench", "platform": "omni",
                                                "start": start, "goal": result["goal"]})
                        start = plan["solution"][-1][:7]
                        if name == "carrot" and number == 1:
                            grasp = Rotation.from_quat(start[3:7])
                            np.testing.assert_allclose(grasp.apply(fixture["directions"]["blade axis"]), [1, 0, 0], atol=.01)
                            np.testing.assert_allclose(grasp.apply(fixture["directions"]["blade normal"]),
                                                       fixture["fixed"]["table normal"], atol=.01)
                        if name == "carrot" and number == 2 and program is stage[0]:
                            poses = np.asarray(plan["solution"])
                            xy = np.broadcast_to(fixture["fixed"]["knife handle"][:2], poses[:, :2].shape)
                            np.testing.assert_allclose(poses[:, :2], xy, atol=.001)
                            normal = Rotation.from_quat(poses[:, 3:7]).apply(fixture["directions"]["blade normal"])
                            np.testing.assert_allclose(normal, np.broadcast_to([0, 0, 1], normal.shape), atol=.01)
                            continue
                        if number >= 2:
                            poses = np.asarray(plan["solution"])
                            # The lift may rotate the tool. Subsequent trajectories keep its orientation.
                            quaternions = poses[-1:, 3:7] if number == 2 and name != "typing" else poses[:, 3:7]
                            rotations = Rotation.from_quat(quaternions)
                            if name == "pen":
                                self.assertIn("perpendicularity_cost", program["source"])
                                axes = rotations.apply(fixture["directions"]["pen axis"])
                                normal = np.broadcast_to(fixture["fixed"]["cup normal"], axes.shape)
                                np.testing.assert_allclose(axes, normal, atol=.01)
                            elif name == "carrot":
                                blade = rotations.apply(fixture["directions"]["blade axis"])
                                normal = rotations.apply(fixture["directions"]["blade normal"])
                                np.testing.assert_allclose(blade @ fixture["fixed"]["carrot axis"], 0, atol=.01)
                                np.testing.assert_allclose(normal @ fixture["fixed"]["table normal"], 0, atol=.01)
                                edge = rotations.apply(fixture["directions"]["blade cutting direction"])
                                np.testing.assert_allclose(edge, np.broadcast_to([0, 0, -1], edge.shape), atol=.01)
                                if number == 4:
                                    tip = poses[-1, :3] + rotations[-1].apply(fixture["local"]["cutting edge"])
                                    np.testing.assert_allclose(tip, fixture["fixed"]["cut point"], atol=.0001)
                            else:
                                approaches = rotations.apply(fixture["directions"]["gripper approach"])
                                np.testing.assert_allclose(approaches, np.broadcast_to([0, 0, -1], approaches.shape), atol=.01)
                                if number in (2, 4):
                                    key = "H key" if number == 2 else "I key"
                                    pressed_surface = np.array(fixture["fixed"][key])
                                    pressed_surface[2] -= fixture["keycap"]["travel"]
                                    tip = poses[-1, :3] + rotations[-1].apply(fixture["local"]["gripper tip"])
                                    np.testing.assert_allclose(tip, pressed_surface, atol=.0001)

    def test_meta_world_captured_tasks(self):
        for name in ("shelf-place", "button-top", "button-side", "handle-press"):
            with self.subTest(task=name):
                case = load(f"workbench/{name}/task.json")
                start = case["fixture"]["start"]
                for part in case["perception"]["parts"]:
                    mask = call(evaluate, {"type": "mask", "source": part["source"], "width": 320, "height": 240,
                                           "runs": part["runs"]})
                    self.assertEqual(mask["pixels"], part["pixels"])
                for stage in case["stages"]:
                    record = stage["record"]
                    program = next(f for f in record["functions"] if f["kind"] == "subgoal")
                    path = next((f for f in record["functions"] if f["kind"] == "path"), {})
                    goal = call(solve_workbench_goal, {"platform": "meta", "fixture": case["fixture"],
                                    "record": {**record, "action": stage["action"]}, "program": program,
                                    "start": start, "measured": stage["measured"]})
                    plan = self.check_path({"type": "workbench-path", "stage": "workbench", "platform": "meta",
                                    "start": start, "goal": goal["goal"], "parts": record["snapshots"]["latest"],
                                    "moving": record["moving"], "pathSource": path.get("source"),
                                    "pathName": path.get("name")})
                    start = plan["solution"][-1][:7]


if __name__ == "__main__":
    unittest.main()
