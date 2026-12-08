"""Extract the published path planner's browser-compatible functions and config."""

import ast
import json
from pathlib import Path
import textwrap

import yaml



from layout import ASSETS, RELEASE

def functions(file, *names):
    source = (RELEASE / file).read_text()
    nodes = {node.name: node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef)}
    return "\n\n".join(textwrap.dedent(ast.get_source_segment(source, nodes[name], padded=True)) for name in names)


def main():
    config = yaml.safe_load((RELEASE / "metaworld_experiment/configs/config.yaml").read_text())
    planner = dict(config["path_solver"], bounds_min=[-0.2, -0.2, 0.2], bounds_max=[0.8, 0.8, 0.8],
                   opt_pos_step_size=0.10, opt_rot_step_size=0.20, sampling_maxfun=260,
                   constraint_tolerance=0.005, minimizer_options={"maxiter": 110})
    # Run the same math with NumPy in Pyodide. Numba is omitted by extracting the
    # function definitions, and transform_geometry uses the supplied utils scope.
    data = {
        "transform": functions("transform_utils.py", "pose2mat", "quat2mat", "mat2quat", "euler2mat", "mat2euler",
                               "euler2quat", "quat2euler", "quat_slerp_jitted", "convert_pose_euler2mat",
                               "convert_pose_mat2quat", "convert_pose_quat2mat", "convert_pose_euler2quat"),
        "utils": functions("utils.py", "normalize_vars", "unnormalize_vars", "transform_geometry", "get_samples_jitted",
                           "angle_between_rotmat", "fit_b_spline", "sample_from_spline", "linear_interpolate_poses",
                           "spline_interpolate_poses", "get_linear_interpolation_steps", "_center_geometry")
                           .replace("    import utils\n", "", 1),
        "path": functions("path_solver.py", "objective", "__init__", "_check_opt_result", "solve"),
        "process": functions("omnigibson_experiment/main_omnigibson.py", "process_path"),
        "process_mw": functions("metaworld_experiment/main_mw.py", "_process_path"),
        "config": {"path": planner, "interpolation": {key: config["main"][key] for key in
                                                       ("interpolate_pos_step_size", "interpolate_rot_step_size")}},
    }
    (ASSETS / "fridge/path-source.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
