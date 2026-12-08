"""Execute a released function on captured solver inputs."""

import json
import sys

import numpy as np


def evaluate(payload, emit=None):
    data = json.loads(payload)
    wanted = data.get("trace", False)
    events = []
    seen = set()

    def trace(frame, event, arg):
        if event == "call" and not frame.f_code.co_filename.startswith("<geo:"):
            return None
        if event == "line" and frame.f_code.co_name != "<module>":
            key = (frame.f_code.co_filename[5:-1], frame.f_lineno)
            if key not in seen:
                events.append(key)
                seen.add(key)
                if emit is not None:
                    emit(json.dumps({"kind": "line", "key": key[0], "line": key[1]}))
        return trace

    saved = sys.gettrace()
    if wanted:
        sys.settrace(trace)
    try:
        result = json.loads(run(data, emit))
    finally:
        if wanted:
            sys.settrace(saved)
    if wanted:
        result["trace"] = events
    return json.dumps(result)


def run(data, emit=None):
    kind = data["type"]
    if kind == "fridge-grasp":
        door = np.array(data["door"], dtype=float)
        handle = np.array(data["handle"], dtype=float)
        candidates = data["candidates"]

        def grasp(name):
            if name != "the handle of the fridge":
                raise ValueError(name)
            return candidates

        parts = {"the door of the fridge": door, "the handle of the fridge": handle}

        def get_point_cloud(name, timestamp):
            return parts[name]

        scope = {"get_point_cloud": get_point_cloud, "grasp": grasp}
        exec(compile(data["source"], "<geo:fridge_grasp>", "exec"), scope)
        costs = []
        for i, pose in enumerate(scope["stage_1_subgoal_constraint1"]()):
            center = np.array(pose["center"])
            for name in ("approach", "binormal"):
                axis = np.array(pose[name])
                parts[f"the gripper {name} of the robot"] = center + np.outer([-0.04, 0, 0.04], axis)
            approach = float(scope["stage_1_subgoal_constraint2"]())
            binormal = float(scope["stage_1_subgoal_constraint3"]())
            costs.append([approach, binormal, approach + binormal])
            if emit is not None:
                emit(json.dumps({"kind": "grasp", "index": i + 1, "terms": costs[-1]}))
        best = int(np.argmin([row[2] for row in costs]))
        return json.dumps({"costs": costs, "best": best, "candidate": candidates[best]})

    if kind == "mask":
        scope = {"np": np}
        exec(compile(data["source"], "<geo:hinge_mask>", "exec"), scope)
        mask = np.zeros(data["width"] * data["height"], dtype=bool)
        for start, length in data["runs"]:
            mask[start:start + length] = True
        result = np.asarray(scope["segment_object"](mask.reshape(data["height"], data["width"])))
        flat = result.astype(bool).ravel()
        edges = np.flatnonzero(np.diff(np.r_[False, flat, False]))
        return json.dumps({"pixels": int(flat.sum()),
                           "runs": [[int(a), int(b - a)] for a, b in edges.reshape(-1, 2)]})
    if kind == "door-template":
        # The prompt provides the objective body and specifies a 60 degree turn.
        # This harness supplies a named function and illustrative 3D point clouds.
        hinge = np.array([[0.0, 0.0, z] for z in np.linspace(0.0, 0.8, 5)])
        reference = np.array([[x, 0.0, z]
                              for x in np.linspace(0.05, 0.55, 9)
                              for z in np.linspace(0.1, 0.7, 7)])
        handle_reference = np.array([[0.52, 0.05, z] for z in np.linspace(0.35, 0.55, 5)])
        handle_candidate = handle_reference
        candidate = reference

        def points(name, timestamp):
            if name == "the hinge of the door":
                return hinge
            if name == "the handle of the fridge":
                return handle_reference if timestamp == -2 else handle_candidate
            return reference if timestamp == -2 else candidate

        scope = {"np": np, "get_point_cloud": points, "angle_degrees": float(data.get("targetAngle", 60.0))}
        stage = int(data.get("stageNumber", 2))
        subgoal = f"stage_{stage}_subgoal_constraint1"
        source = data["source"].replace("stage_?_subgoal_constraint1", subgoal, 1)
        exec(compile(source, "<geo:door>", "exec"), scope)
        exec(compile(data["pathSource"], "<geo:fridge_hinge_path>", "exec"), scope)
        costs = []
        path_costs = []
        offset = float(data.get("handleOffset", 0))
        for value in data["angles"]:
            cos, sin = np.cos(np.deg2rad(value)), np.sin(np.deg2rad(value))
            rotation = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            candidate = reference @ rotation.T
            outward = handle_reference[0, :2] / np.linalg.norm(handle_reference[0, :2])
            handle_candidate = (handle_reference + offset * np.r_[outward, 0]) @ rotation.T
            costs.append(float(scope[subgoal]()))
            path_costs.append(float(scope[f"stage_{stage}_path_constraint1"]()))
            if emit is not None:
                emit(json.dumps({"kind": "angle", "angle": value, "cost": costs[-1]}))
        return json.dumps({"costs": costs, "pathCosts": path_costs, "pointCount": len(reference)})

    latest = data["snapshots"]["latest"]
    first = data["snapshots"].get("first", latest)
    current = np.array(data["current"])
    delta = np.array(data["pose"][:3]) - current
    moving = set(data["moving"])

    def get_point_cloud(name, timestamp=-1):
        if timestamp == -1:
            points = np.array(latest[name])
            return points + delta if name in moving else points
        return np.array(first[name] if timestamp == 0 else latest[name])

    def grasp(name):
        xyz = current if not name.strip() else np.mean(latest[name], axis=0) + [0, 0, 0.1]
        return {"subgoal_pos": [*xyz.tolist(), 0, 0, 0, 1]}

    def release():
        pass

    scope = {"np": np, "get_point_cloud": get_point_cloud, "segment": get_point_cloud,
             "grasp": grasp, "release": release}
    costs = []
    for program in data["functions"]:
        exec(program["source"], scope)
        result = scope[program["name"]]()
        if isinstance(result, dict):
            return json.dumps({"command": "grasp", "target": result["subgoal_pos"][:3]})
        if result is None:
            return json.dumps({"command": "release"})
        value = float(result)
        costs.append(value if np.isfinite(value) else None)
    weighted = 600.0 * sum(float(np.clip(value, 0, 20000)) for value in costs if value is not None)
    motion = float(np.abs(delta).sum() * 4 + np.abs(data["pose"][3:]).sum() * 80)
    return json.dumps({"raw": costs, "weighted": weighted, "motion": motion, "total": weighted + motion})
