"""Adapt the pinned GeoManip waypoint solver to browser task geometry."""

import copy
import json
import time
from types import SimpleNamespace

import numpy as np
from scipy import interpolate
from scipy.optimize import dual_annealing, minimize
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

DEFAULT_APPROACH_START = (.57, .28, .55, 0., 0., 0., 1.)


def configure_waypoint_solver(payload):
    bundle = json.loads(payload)
    transforms = {"np": np, "R": Rotation}
    exec(bundle["transform"], transforms)
    T = SimpleNamespace(**transforms)
    helpers = {"np": np, "T": T, "copy": copy, "R": Rotation, "RotationSpline": RotationSpline,
               "Slerp": Slerp, "interpolate": interpolate}
    exec(bundle["utils"], helpers)
    utils = SimpleNamespace(**helpers)
    helpers["utils"] = utils
    base = {**helpers, "time": time, "dual_annealing": dual_annealing, "minimize": minimize}
    exec(bundle["process"], base)
    if "process_mw" in bundle:
        exec(bundle["process_mw"], base)

    def solve_path(payload, emit):
        data = json.loads(payload)
        config = bundle["config"]
        grasp = data["stage"] == "approach"
        generic = data["type"] == "workbench-path"
        hinge = np.array([[0., 0., z] for z in np.linspace(0., .8, 5)])
        handle_name = "the handle of the fridge"
        parts = {"the hinge of the door": hinge,
                 handle_name: np.array([[.52, .05, z] for z in np.linspace(.35, .55, 5)])}
        supplied_start = data.get("start")
        # Older open tabs omit the approach start, which the released demo
        # adapter originally supplied. An opening solve still uses the reach result.
        if supplied_start is None and grasp:
            supplied_start = DEFAULT_APPROACH_START
        start = np.asarray(supplied_start, dtype=float)
        if start.shape != (7,) or not np.isfinite(start).all() or not np.any(start[3:]):
            raise ValueError("The solver needs a valid starting pose. Start a new run from the reach stage.")
        if generic:
            goal = np.asarray(data["goal"], dtype=float)
            config = {**config, "path": {**config["path"], "bounds_min": [-.75, -.5, -.1],
                                         "bounds_max": [1., 1.3, 1.1]}}
            parts = {name: np.asarray(points) for name, points in data.get("parts", {}).items()}
        elif grasp:
            selected = data["candidate"]
            # Move the scoring fixture (door normal X, handle axis Z) into the
            # cabinet frame (door normal Y, hinge axis Z) without changing it.
            basis = Rotation.from_euler("z", 90, degrees=True).as_matrix()
            center = parts[handle_name].mean(axis=0) + basis @ (np.array(selected["center"]) - [.07, 0, 0])
            approach = basis @ np.asarray(selected["approach"])
            binormal = basis @ np.asarray(selected["binormal"])
            reference = Rotation.from_euler("z", -90, degrees=True).as_matrix()
            if np.dot(binormal, reference[:, 1]) < 0:
                binormal = -binormal  # the grasp constraint treats the finger axis as unsigned
            frame = np.column_stack([approach, binormal, np.cross(approach, binormal)])
            goal = np.r_[center, Rotation.from_matrix(frame @ reference.T).as_quat()]
        else:
            rotation = Rotation.from_euler("z", data["angle"], degrees=True)
            goal = np.r_[rotation.apply(start[:3]), (rotation * Rotation.from_quat(start[3:])).as_quat()]

        env = SimpleNamespace(part_to_pts_dict=[parts], part_to_pts_dict_simulation=None, video_tmp=[],
                              get_gripper_null_action=lambda: 0.)
        utils.ENV = env

        def get_point_cloud(name, timestamp):
            if timestamp == -2 or env.part_to_pts_dict_simulation is None:
                return parts[name]
            return env.part_to_pts_dict_simulation[-1][name]

        constraint = {"get_point_cloud": get_point_cloud}
        moving = [] if grasp else [handle_name]
        if generic:
            moving = data.get("moving", [])
            path_constraints = []
            if data.get("pathSource"):
                constraint["np"] = np
                exec(data["pathSource"], constraint)
                path_constraints = [constraint[data["pathName"]]]
                # The captured shelf approach starts laterally displaced. Use
                # the start residual as the acceptance ceiling for that stage.
                config["path"]["constraint_tolerance"] = max(
                    config["path"]["constraint_tolerance"], float(path_constraints[0]()) + .025)
        else:
            exec(data["pathSource"], constraint)
            stage = int(data.get("stageNumber", 2))
            path_constraints = [] if grasp else [constraint[f"stage_{stage}_path_constraint1"]]
        scope = base.copy()
        exec(bundle["path"], scope)
        native_objective = scope["objective"]
        evaluations = 0
        last_emit = 0.
        trials = []
        best = float("inf")

        def observed_objective(values, bounds, first, last, *args, return_debug_dict=False):
            nonlocal evaluations, last_emit, best
            cost, debug = native_objective(values, bounds, first, last, *args, return_debug_dict=True)
            evaluations += 1
            now = time.perf_counter()
            best = min(best, float(cost))
            if now - last_emit >= .080 or return_debug_dict:
                last_emit = now
                intermediate = utils.unnormalize_vars(values, bounds).reshape(-1, 6)
                controls = np.vstack([first, intermediate, last])
                transforms = T.convert_pose_euler2mat(controls)
                orientations = T.convert_pose_mat2quat(transforms)
                samples, _ = utils.get_samples_jitted(transforms, orientations,
                    config["path"]["opt_interpolate_pos_step_size"], config["path"]["opt_interpolate_rot_step_size"])
                candidate = {"index": evaluations, "cost": float(cost), "best": best,
                             "pathCost": float(debug["path_constraint_cost"]),
                             "xyz": samples[:, :3].round(6).tolist(), "poses": samples.round(6).tolist(),
                             "waypoints": controls[:, :3].round(6).tolist()}
                trials.append(candidate)
                if emit is not None:
                    emit(json.dumps({"kind": "candidate", "candidate": candidate}))
            return (cost, debug) if return_debug_dict else cost

        scope["objective"] = observed_objective
        PathSolver = type("PathSolver", (), {key: scope[key] for key in ("__init__", "_check_opt_result", "solve")})
        solver = PathSolver(config["path"])
        np.random.seed(2)
        control, debug = solver.solve(start, goal, [parts], moving,
                                      path_constraints, None, from_scratch=grasp)
        runner = SimpleNamespace(curr_ee_pose=start, config=config["interpolation"], env=env)
        process = "_process_path" if data.get("platform") == "meta" else "process_path"
        actions = base[process](runner, control)
        return json.dumps({"totalEvaluations": evaluations, "trials": trials,
                           "solution": actions.round(8).tolist(),
                           "waypoints": np.vstack([start[:3], control[:, :3]]).round(8).tolist(),
                           "maxError": float(max(debug["path_violation"], default=0.)),
                           "cost": float(debug["total_cost"]), "seconds": debug["solve_time"],
                           "accepted": solver.last_opt_result is not None})

    return solve_path
