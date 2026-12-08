"""Evaluate workbench subgoals on reconstructed or recorded task geometry."""

import json
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.transform import Rotation


def solve_workbench_goal(payload, emit=None):
    data = json.loads(payload)
    fixture = data["fixture"]
    start = np.asarray(data["start"])
    program = data["program"]
    platform = data["platform"]
    if platform == "meta":
        record = data["record"]
        current = np.asarray(record["current"])
        clouds = {name: np.asarray(points) for name, points in record["snapshots"]["latest"].items()}
        moving = set(record["moving"])
        measured = np.asarray(data["measured"])
        pose = measured[0]
        action = record.get("action")

        def get_point_cloud(name, timestamp=-1):
            points = clouds[name]
            return points + pose - current if timestamp == -1 and name in moving else points

        scope = {"np": np, "get_point_cloud": get_point_cloud, "segment": get_point_cloud,
                 "grasp": lambda name: "grasp", "release": lambda: None}
        exec(compile(program["source"], "<geo:workbench>", "exec"), scope)
        evaluate = scope[program["name"]]
        evaluations = 0

        def objective(t):
            nonlocal pose, evaluations
            position = np.clip(t, 0, len(measured) - 1)
            k = min(int(position), len(measured) - 2)
            pose = measured[k] + (position - k) * (measured[k + 1] - measured[k])
            raw = evaluate()
            evaluations += 1
            # Exact generated cost, restricted to the captured feasible samples.
            # A terminal tie-break keeps invariant programs, e.g. handle press, meaningful.
            return float(raw) + 1e-7 * (len(measured) - 1 - t)

        if action:
            evaluate()
            xyz, cost = measured[-1], 0.
        else:
            ranked = [objective(k) for k in range(len(measured))]
            index = int(np.argmin(ranked))
            near = minimize_scalar(objective, bounds=(max(0, index - 1), min(index + 1, len(measured) - 1)),
                                   method="bounded", options={"xatol": 1e-5})
            winner = min([index, near.x], key=objective)
            objective(winner)
            xyz, cost = pose, float(evaluate())
        return json.dumps({"goal": [*xyz.tolist(), *start[3:].tolist()], "value": cost,
                           "evaluations": evaluations, "action": action})

    seed = np.deg2rad(program["seed"])
    fixed = {name: np.asarray(v) for name, v in fixture["fixed"].items()}
    vectors = {name: np.asarray(v) for name, v in fixture["directions"].items()}
    local = {name: np.asarray(v) for name, v in fixture["local"].items()}
    pose = np.r_[start[:3], seed]
    rotation = Rotation.from_euler("xyz", seed)
    evaluations = 0
    seen = set()
    previous = sys.gettrace()

    def get_point_cloud(name):
        if name in fixed:
            return fixed[name]
        if name in vectors:
            return rotation.apply(vectors[name])
        return pose[:3] + rotation.apply(local[name])

    def trace(frame, event, args):
        if frame.f_code.co_filename != "<geo:workbench>":
            return None
        if event == "line" and frame.f_lineno not in seen:
            seen.add(frame.f_lineno)
            if emit:
                emit(json.dumps({"kind": "line", "line": frame.f_lineno}))
        return trace

    scope = {"np": np, "get_point_cloud": get_point_cloud}
    exec(compile(program["source"], "<geo:workbench>", "exec"), scope)
    evaluate = scope[program["name"]]

    def objective(candidate):
        nonlocal pose, rotation, evaluations
        pose = candidate
        rotation = Rotation.from_euler("xyz", candidate[3:])
        evaluations += 1
        return float(evaluate()) + 1e-4 * np.square(candidate[3:] - seed).sum()

    sys.settrace(trace)
    try:
        objective(pose)
    finally:
        sys.settrace(previous)
    optimum = minimize(objective, pose, method="L-BFGS-B",
                       bounds=[(-.1, .8), (-.15, .8), (.25, .85)] +
                              [(value - .35, value + .35) for value in seed],
                       options={"maxiter": 80, "ftol": 1e-11})
    objective(optimum.x)
    residual = float(evaluate())
    if not np.isfinite(residual) or residual > 1e-3:
        raise ValueError(f"Geometric subgoal residual remained {residual:.5f}.")
    return json.dumps({"goal": [*pose[:3].tolist(), *rotation.as_quat().tolist()],
                       "value": residual, "evaluations": evaluations})
