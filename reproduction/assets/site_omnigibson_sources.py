"""Extract exact OmniGibson source and published prompt examples for the site."""

import ast
import json
from pathlib import Path

from layout import ASSETS, RELEASE

OG = "omnigibson_experiment/main_omnigibson.py"
ENV = "omnigibson_experiment/og_environment.py"
PROMPT = "vlm_query/prompt_template.txt"
SAFE = "vlm_query/open_safe_boxs/stage_2_target_constraints.txt"
EDGE = "vlm_query/open_safe_boxs/program_segm_the-hinge-of-the-safe-box.txt"
GENERATOR = "constraint_generation.py"
BASELINE_URL = "https://github.com/CUHKWilliam/GeoManip-release/blob/34e5c859534bbf93e777f73483e99416ee559566/"
REFACTORED_FILES = {OG, GENERATOR, "geometry_parser.py", "path_solver.py", "utils.py"}

# These ranges keep the original Python intact while grouping the statements
# that produce each geometry or solver output in the workbench.
FRIDGE_BLOCKS = {
    "mw_register": [
        ("Segment the part and lift it with MuJoCo depth", "mask = self.segment(", "pts = process_point_cloud", None),
    ],
    "mw_interpolation": [
        ("Spline-interpolate the solved Meta-World waypoints", "full_control_points =", "return ee_action_seq", None),
    ],
    "parser": [
        ("Ground and crop the named object", "obj_name = obj_description", "obj_image = image_source", None),
        ("Propose and filter SAM masks", "masks_dict = self.mask_generator", "masks = masks2", None),
        ("Build the RGB / mask pairs", "for idx in range(len(masks))", "masks2.append(mask2)", None),
        ("Build the mask selection prompt", "contents = []", "messages.append(", None),
        ("Ask the VLM to select a candidate", "reply1 = query_vlm_model", "part = reply1.split", None),
        ("Ask the VLM to write the part program", "segm_prompt2 = SEGM_PROMPT2", "code = \"## mask_indice", None),
    ],
    "segment": [
        ("Lift the part mask to 3D", "mask = self.segment(", "part_to_pts_dict_latest[obj_part] = pts", "handle"),
    ],
    "hinge_mask": [
        ("Allocate the hinge mask", "H, W =", "mask_output = np.zeros_like", "door"),
        ("Extract the door’s right edge", "# Iterate through each row", "return mask_output", "hinge"),
    ],
    "fridge_grasp": [
        ("Fit a principal direction", "def principal_direction", "return vectors", None),
        ("Generate grasps at the handle", "def stage_1_subgoal_constraint1", "return grasp(", "handle"),
        ("Score alignment with the door normal", "def stage_1_subgoal_constraint2", "return 5.0 * (1.0", "door"),
        ("Score closing across the handle", "def stage_1_subgoal_constraint3", "return 5.0 * abs", "handle"),
    ],
    "grasp_action": [
        ("Advance and close the fingers", "pregrasp_pose =", "self.register_moving_part_names(grasp=True)", "handle"),
    ],
    "door": [
        ("Read the reference and candidate clouds", "pc1 =", "pc2 =", "door"),
        ("Fit the hinge axis with PCA", "# Step 1:", "door_axis= -door_axis", "hinge"),
        ("Construct the rotation matrix", "# Step 2:", "rotation_matrix =", "hinge"),
        ("Score the candidate against the rotated target", "# Step 4:", "return cost", "door"),
    ],
    "fridge_hinge_path": [
        ("Extract the hinge origin and axis", "hinge =", "axis = vectors", "hinge"),
        ("Measure the handle’s radius error", "original_center =", "return abs(", "handle"),
    ],
    "path_solver": [
        ("Search waypoints with dual annealing", "opt_result = dual_annealing(", ")", None),
        ("Refine waypoints with SLSQP", "opt_result = minimize(", ")", None),
    ],
    "path_obj": [
        ("Build and sample the candidate path", "# unnormalize variables and do conversion", "start_idx, end_idx", None),
        ("Score constraints at each waypoint", "if path_constraints is not None", "path_constraint_cost += np.clip", None),
    ],
    "interpolation": [
        ("Interpolate the selected control poses", "# spline interpolate the path", "dense_path = spline_interpolate_poses", None),
    ],
    "queue": [
        ("Send the solved waypoints in order", "self.action_queue = next_path.tolist()", "count += 1", None),
    ],
    "execute": [
        ("Hold the final pose and save the rollout", "if self.stage == self.program_info", "return", None),
    ],
}


def geometry_blocks(entry, specs):
    rows = entry["source"].splitlines()
    blocks = []
    for name, start, end, part in specs:
        first = next(i for i, row in enumerate(rows) if start in row)
        if end == ")":
            last = next(i for i in range(first + 1, len(rows)) if rows[i].strip() == end)
        else:
            last = next(i for i in range(first, len(rows)) if end in rows[i])
        if last <= first:
            raise ValueError(f"{name} must include multiple source lines")
        blocks.append({"title": name, "first": first + 1, "last": last + 1, "part": part})
    return blocks


def excerpt(title, file, first, last, provenance="Released implementation"):
    lines = (RELEASE / file).read_text().splitlines()
    entry = {"title": title, "file": file, "line": first, "provenance": provenance,
             "source": "\n".join(lines[first - 1:last])}
    if file in REFACTORED_FILES:
        entry.update(url=BASELINE_URL + file, linkText="View original release source")
    return entry


def function(title, file, name, provenance="Released implementation"):
    source = (RELEASE / file).read_text()
    node = next(node for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return excerpt(title, file, node.lineno, node.end_lineno, provenance)


def main():
    sources = {
        "task": function("Task setup and generator inputs", OG, "perform_task"),
        "generator": function("Generate or load the stage functions", GENERATOR, "cost_fns_generation"),
        "save": function("Parse and save stage functions", GENERATOR, "parse_and_save_cost_fns"),
        "grasp": function("Generate GPD candidates from the part cloud", "utils.py", "grasp_all_candidates"),
        "grasp_score": function("Original grasp scorer · geometry + scene terms", "utils.py", "select_grasp_with_constraints"),
        "grasp_action": function("Execute the grasp", OG, "execute_grasp_action"),
        "segment": function("Register geometry from part masks", ENV, "register_geometry"),
        "mw_register": excerpt("Meta-World · register part geometry",
            "metaworld_experiment/metaworld2/metaworld/envs/mujoco/mujoco_env.py", 383, 412),
        "mw_interpolation": excerpt("Meta-World · interpolate the solved controls",
            "metaworld_experiment/main_mw.py", 547, 562),
        "parser": function("Detect, select and process part masks", "geometry_parser.py", "parse"),
        "pose": function("Choose or solve the stage subgoal", OG, "get_next_subgoal"),
        "path": function("Refine the path to the subgoal", OG, "get_next_path"),
        "path_obj": function("Evaluate dense path samples", "path_solver.py", "objective"),
        "path_solver": function("Optimize the intermediate poses", "path_solver.py", "solve"),
        "interpolation": function("Interpolate waypoint poses", OG, "process_path"),
        "execute": function("Execute the stage sequence", OG, "execute"),
        "queue": function("OmniGibson plans, queues, then executes", OG, "execute"),
        "hinge_mask": function("Segment the rotation axis · right-edge mask", EDGE, "segment_object",
                               "The fridge prompt selects the right door edge. This matching generated edge program is released with the safe-box task."),
        "release": function("Execute the release", OG, "execute_release_action"),
        "safe": excerpt("Safe-box hinge cost", SAFE, 1, len((RELEASE / SAFE).read_text().splitlines()),
                        "Generated program for the safe box task"),
        "fridge_grasp": {
            "title": "Fridge grasp · stage cost functions",
            "url": "https://arxiv.org/html/2501.09783v1#A2",
            "linkText": "Paper constraints",
            "provenance": "Executable reconstruction of Appendix A.2, using the release’s PCA and ×5 dot-product penalties.",
            "source": (ASSETS / "fridge-grasp.py").read_text().rstrip(),
        },
        "fridge_hinge_path": {
            "title": "Fridge path · preserve handle radius",
            "url": "https://arxiv.org/html/2501.09783v1#A2",
            "linkText": "Paper constraint",
            "provenance": "Executable reconstruction of the door-opening path constraint in Appendix A.2.",
            "source": (ASSETS / "fridge-hinge-path.py").read_text().rstrip(),
        },
    }
    lines = (RELEASE / PROMPT).read_text().splitlines()
    examples = {
        "door": ("Door rotation cost", "for opening the door", "Released prompt template for a generic door"),
        "blade": ("Blade alignment prompt", "cucumber is perpendicular to the plane", "Released prompt template for cutting cucumber"),
        "above": ("Knife offset prompt", "cucumber is directly above", "Released prompt template for cutting cucumber"),
    }
    for key, (title, marker, provenance) in examples.items():
        match = next(i for i, line in enumerate(lines) if marker in line)
        end = next(i for i in range(match, len(lines)) if lines[i].strip() == "return cost")
        sources[key] = excerpt(title, PROMPT, match, end + 1, provenance)
    for key, specs in FRIDGE_BLOCKS.items():
        sources[key]["blocks"] = geometry_blocks(sources[key], specs)
    (ASSETS / "omni-source.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    main()
