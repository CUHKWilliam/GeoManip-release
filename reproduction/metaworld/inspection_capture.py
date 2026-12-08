"""Record the inputs and evaluations of the existing Meta-World planner."""

import ast
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import subgoal_solver
from utils import unnormalize_vars


def run_lengths(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask.ravel(), False]))
    return [[int(start), int(stop - start)] for start, stop in edges.reshape(-1, 2)]


def programs_for_stage(program, stage):
    result = []
    for kind in ("subgoal", "target", "path"):
        path = program / f"stage_{stage}_{kind}_constraints.txt"
        if not path.is_file():
            continue
        source = path.read_text()
        functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
        for node in functions:
            result.append({
                "name": node.name,
                "kind": kind,
                "file": path.name,
                "constraint": (ast.get_docstring(node) or "").removeprefix("constraints: ").strip(),
                "source": ast.get_source_segment(source, node),
            })
    return result


class InspectionCapture:
    def __init__(self, executor, destination, program):
        self.executor = executor
        self.destination = destination
        self.program = program
        self.stages = []
        self.parts = []
        self.depth_range = []
        self.active_stage = None

    def capture(self, run):
        env = self.executor.env
        register = env.register_keypoints
        get_subgoal = self.executor._get_next_subgoal
        solve = subgoal_solver.SubgoalSolver.solve
        objective = subgoal_solver.objective
        env.register_keypoints = self.wrap_registration(register)
        self.executor._get_next_subgoal = self.wrap_stage(get_subgoal)
        subgoal_solver.SubgoalSolver.solve = self.wrap_solve(solve)
        subgoal_solver.objective = self.wrap_objective(objective)
        try:
            result = run()
        finally:
            env.register_keypoints = register
            self.executor._get_next_subgoal = get_subgoal
            subgoal_solver.SubgoalSolver.solve = solve
            subgoal_solver.objective = objective
        capture = {"case": self.program.name, "stages": self.stages,
                   "parts": self.parts, "depthRange": self.depth_range}
        (self.destination / "inspection.json").write_text(
            json.dumps(capture, separators=(",", ":"), allow_nan=False)
        )
        return result

    def wrap_registration(self, register):
        def observed(parts, program, camera, resolution, seed=0):
            # Record exactly the aligned observation and masks consumed by registration.
            env = self.executor.env
            original_get_obs = env.get_obs
            domain = register.__func__.__globals__
            original_mask = domain["simulator_mask"]
            observation = None
            masks = {}

            def observe_frame(*args, **kwargs):
                nonlocal observation
                observation = original_get_obs(*args, **kwargs)
                return observation

            def observe_mask(env, description, segments, points):
                mask = original_mask(env, description, segments, points)
                geom_ids = np.unique(segments[..., 1][mask])
                raw = (segments[..., 0] == segments[..., 0][mask][0]) & np.isin(
                    segments[..., 1], geom_ids,
                )
                masks[description] = (raw, mask)
                return mask

            env.get_obs = observe_frame
            domain["simulator_mask"] = observe_mask
            try:
                register(parts, program, camera, resolution, seed=seed)
            finally:
                env.get_obs = original_get_obs
                domain["simulator_mask"] = original_mask
            imageio.imwrite(self.destination / "sensor.png", observation["rgb"])
            depth = np.abs(np.array(observation["depth"], dtype=float))
            near, far = np.percentile(depth[np.isfinite(depth)], [3, 95])
            self.depth_range = [float(near), float(far)]
            depth = np.nan_to_num((depth - near) / (far - near), nan=1, posinf=1)
            imageio.imwrite(self.destination / "depth.png",
                            (255 * (1 - np.clip(depth, 0, 1))).astype("uint8"))
            cached = env.part_to_pts_dict[-1]
            for name, (raw, final) in masks.items():
                points = cached[name]
                self.parts.append({
                    "name": name,
                    "raw": run_lengths(raw),
                    "selected": run_lengths(final),
                    "rawPixels": int(raw.sum()),
                    "selectedPixels": int(final.sum()),
                    "points": points.round(6).tolist(),
                    "center": points.mean(axis=0).tolist(),
                })
        return observed

    def wrap_stage(self, get_subgoal):
        def observed(*args, **kwargs):
            env = self.executor.env
            stage = self.executor.stage
            record = {
                "stage": stage,
                "functions": programs_for_stage(self.program, stage),
                "current": self.executor.curr_ee_pose[:3].tolist(),
                "frame": env.curr_path_length,
                "method": None,
                "moving": [],
                "snapshots": {},
                "evaluations": [],
            }
            self.active_stage = record
            self.stages.append(record)
            try:
                pose = get_subgoal(*args, **kwargs)
                record["choice"] = None if pose is None else pose[:3].tolist()
                if record["method"] is None:
                    record["action"] = "release" if pose is None else "grasp"
                    record["snapshots"]["latest"] = {
                        name: points.tolist() for name, points in env.part_to_pts_dict[-1].items()
                    }
                else:
                    trials = record["evaluations"]
                    best = min(trials, key=lambda row: row[4])
                    if not np.allclose(best[1][:3], record["choice"], rtol=0, atol=1e-8):
                        raise RuntimeError(f"Stage {stage} choice differs from recorded minimum")
                    record["best"] = best[0]
                return pose
            finally:
                self.active_stage = None
        return observed

    def wrap_solve(self, solve):
        def observed(solver, ee_pose, history, moving_parts, *args, **kwargs):
            record = self.active_stage
            record["method"] = "Dual annealing + SLSQP" if kwargs.get("from_scratch") or (
                solver.last_opt_result is None
            ) else "SLSQP"
            record["moving"] = sorted(set(moving_parts))
            record["snapshots"] = {
                label: {name: points.tolist() for name, points in snapshot.items()}
                for label, snapshot in (("first", history[0]), ("latest", history[-1]))
            }
            pose, debug = solve(solver, ee_pose, history, moving_parts, *args, **kwargs)
            record["solverMessage"] = str(debug["msg"])
            return pose, debug
        return observed

    def wrap_objective(self, objective):
        def observed(opt_vars, bounds, *args, return_debug_dict=False, **kwargs):
            cost, debug = objective(opt_vars, bounds, *args, return_debug_dict=True, **kwargs)
            if not return_debug_dict:
                position = unnormalize_vars(opt_vars, bounds).tolist()
                evaluations = self.active_stage["evaluations"]
                evaluations.append([
                    len(evaluations) + 1, position,
                    float(debug["delta_cost"]), float(debug["subgoal_constraint_cost"]),
                    float(cost), [float(value) if np.isfinite(value) else None
                                  for value in debug["subgoal_violation"]],
                ])
            return (cost, debug) if return_debug_dict else cost
        return observed
