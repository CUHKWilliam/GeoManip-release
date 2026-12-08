"""Load and organize trusted GeoManip stage programs."""

import ast
import re
from pathlib import Path
from textwrap import dedent

import numpy as np


def exec_safe(code_str, gvars=None, lvars=None, *, filename="<constraint>"):
    """Execute a trusted program using the historical constraint bindings.

    The name is kept for callers of the released code. This is ordinary
    Python execution with access to built-ins.
    """
    namespace = dict(gvars or {})

    def ignore_nested_eval(*args, **kwargs):
        return None

    namespace.update(exec=ignore_nested_eval, eval=ignore_nested_eval)
    locals_dict = {} if lvars is None else lvars
    exec(compile(code_str, filename, "exec"), namespace, locals_dict)


def load_functions_from_txt(txt_path, function_dict, return_code=False):
    if txt_path is None:
        return []
    path = Path(txt_path)
    source = path.read_text().replace("    import ipdb;ipdb.set_trace()\n", "")
    bindings = {"np": np, **function_dict}
    definitions = {}
    exec_safe(source, bindings, definitions, filename=str(path))
    definitions.pop("__doc__", None)
    functions = list(definitions.values())
    if return_code:
        return {"func": functions, "code": source}
    return functions


def load_stage_constraints(program_dir, num_stages, bindings, *, include_target=False):
    """Load each stage in order, preserving the cached function and source order."""
    program_dir = Path(program_dir)
    kinds = ("subgoal", "path", "target") if include_target else ("subgoal", "path")
    functions = {}
    sources = {}
    for stage in range(1, num_stages + 1):
        stage_functions = {}
        stage_sources = {}
        for kind in kinds:
            path = program_dir / f"stage_{stage}_{kind}_constraints.txt"
            if path.is_file():
                loaded = load_functions_from_txt(path, bindings, return_code=True)
                stage_functions[kind] = loaded["func"]
                stage_sources[kind] = loaded["code"]
            else:
                stage_functions[kind] = []
                stage_sources[kind] = ""
        if include_target:
            stage_functions["subgoal"].extend(stage_functions["target"])
        functions[stage] = stage_functions
        sources[stage] = stage_sources
    return functions, sources


STAGE_FUNCTION = re.compile(r"stage_([1-9][0-9]*)_(subgoal|path|target)_constraint_?[0-9]+")
PYTHON_BLOCK = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
GRIPPER_PARTS = (
    "the gripper of the robot",
    "the gripper approach of the robot",
    "the gripper binormal of the robot",
)


def write_generated_constraints(output, save_dir):
    """Save complete stage functions and return the parts named by the program."""
    groups = {}
    parts = {}
    stages = set()
    for block in PYTHON_BLOCK.findall(output) or [output]:
        code = dedent(block).strip()
        for node in ast.parse(code).body:
            if not isinstance(node, ast.FunctionDef):
                continue
            match = STAGE_FUNCTION.fullmatch(node.name)
            if match is None:
                continue
            stage, kind = match.groups()
            stages.add(int(stage))
            group = groups.setdefault((stage, kind), {})
            group[node.name] = ast.get_source_segment(code, node)
            calls = sorted(
                (call for call in ast.walk(node) if isinstance(call, ast.Call)),
                key=lambda call: (call.lineno, call.col_offset),
            )
            for call in calls:
                if not isinstance(call.func, ast.Name) or call.func.id not in ("get_point_cloud", "grasp"):
                    continue
                if call.args and isinstance(call.args[0], ast.Constant):
                    part = call.args[0].value
                    if isinstance(part, str) and part.strip():
                        parts[part] = None
    if not stages:
        raise ValueError("No numbered stage constraint functions were generated.")

    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for (stage, kind), functions in groups.items():
        path = directory / f"stage_{stage}_{kind}_constraints.txt"
        path.write_text("\n\n".join(functions.values()) + "\n\n")
    return {"num_stage": max(stages), "object_to_segment": list(dict.fromkeys([*parts, *GRIPPER_PARTS]))}
