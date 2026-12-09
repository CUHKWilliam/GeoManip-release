"""Generate executable task costs for reconstructed OmniGibson fixtures."""
import json
from pathlib import Path

from site_omni_frames import ASSETS

DEST = ASSETS / "workbench"
DOWN = [90, 0, 0]
UPRIGHT = [90, -90, 0]
KNIFE_ACROSS = [180, 0, 90]
GRIPPER = {"gripper center": [0, 0, 0], "gripper tip": [0, -.073, 0]}
DIRECTIONS = {"gripper approach": [0, -1, 0]}
KEYCAP = {"size": [.025, .027, .012], "travel": .002}

FIXTURES = {
    "pen": {
        "start": [.18, .19, .53, 0, 0, 0, 1],
        "fixed": {"pen grasp": [.23, .13, .30], "lift target": [.23, .13, .57],
                  "cup opening": [.48, .24, .39], "cup normal": [0, 0, 1]},
        "local": {**GRIPPER, "pen tip": [-.12, 0, 0]},
        "directions": {**DIRECTIONS, "pen axis": [1, 0, 0]},
    },
    "typing": {
        "start": [.18, .06, .54, 0, 0, 0, 1],
        "fixed": {"H key": [.32, .19, .308], "I key": [.40, .24, .308]},
        "keycap": KEYCAP,
        # The Fetch finger STL ends at +31 mm, with its body offset by -25 mm.
        # The viewer maps the mesh's forward X axis to the planner's -Y axis.
        "local": {**GRIPPER, "gripper tip": [0, -.006, 0]}, "directions": DIRECTIONS,
    },
    "carrot": {
        "start": [.18, .16, .55, 0, 0, 0, 1],
        "fixed": {"knife handle": [.39, .12, .30], "lift target": [.39, .12, .46],
                  "carrot axis": [1, 0, 0], "table normal": [0, 0, 1], "cut point": [.37, .31, .321]},
        "knife handle width": .022,
        # In the grasp frame, the flat blade lies in XZ and the edge points along +Z.
        "local": {**GRIPPER, "cutting edge": [-.12, 0, .039]},
        "directions": {**DIRECTIONS, "blade axis": [1, 0, 0], "blade normal": [0, 1, 0],
                       "blade cutting direction": [0, 0, 1]},
    },
}

PEN_GUIDE = 'np.linalg.norm(get_point_cloud("pen axis") - get_point_cloud("cup normal")) ** 2'
DOWN_GUIDE = '(1 + get_point_cloud("gripper approach")[2]) ** 2'
KEY_PRESS_GUIDE = 'np.linalg.norm(get_point_cloud("gripper approach") - [0, 0, -1]) ** 2'
KNIFE_GRASP_GUIDE = (KEY_PRESS_GUIDE
                    + ' + np.linalg.norm(get_point_cloud("blade axis") - [1, 0, 0]) ** 2')
KNIFE_GUIDE = ('np.dot(get_point_cloud("blade axis"), get_point_cloud("carrot axis")) ** 2'
               ' + np.linalg.norm(get_point_cloud("blade cutting direction") + get_point_cloud("table normal")) ** 2')

# title, moving geometry, fixed target, z offset, direction terms, orientation seed
COSTS = {
    "pen": [
        [("Center the gripper over the pen", "gripper center", "pen grasp", 0, DOWN_GUIDE, DOWN)],
        [("Lift until the pen axis is perpendicular to the cup opening", "gripper center", "lift target", 0, PEN_GUIDE, UPRIGHT)],
        [("Center the tip above the cup while keeping the pen perpendicular", "pen tip", "cup opening", .06, PEN_GUIDE, UPRIGHT)],
        [("Insert along the cup normal while keeping the pen perpendicular", "pen tip", "cup opening", -.10, PEN_GUIDE, UPRIGHT)],
    ],
    "typing": [
        [("Orient the closed gripper tip above H", "gripper tip", "H key", .09, KEY_PRESS_GUIDE, DOWN)],
        [("Press H from above", "gripper tip", "H key", -KEYCAP["travel"], KEY_PRESS_GUIDE, DOWN)],
        [("Lift from H before translating", "gripper tip", "H key", .09, KEY_PRESS_GUIDE, DOWN),
         ("Move above I at clearance", "gripper tip", "I key", .09, KEY_PRESS_GUIDE, DOWN)],
        [("Press I from above", "gripper tip", "I key", -KEYCAP["travel"], KEY_PRESS_GUIDE, DOWN)],
    ],
    "carrot": [
        [("Approach across the knife handle", "gripper center", "knife handle", 0, KNIFE_GRASP_GUIDE, DOWN)],
        [("Lift the knife straight up at the grasp orientation", "gripper center", "lift target", 0, KNIFE_GRASP_GUIDE, DOWN),
         ("Turn the raised blade upright while lifting to clearance", "gripper center", "lift target", .05, KNIFE_GUIDE, KNIFE_ACROSS)],
        [("Center the upright blade over the carrot", "cutting edge", "cut point", .09, KNIFE_GUIDE, KNIFE_ACROSS)],
        [("Keep the cutting edge down at the cut point", "cutting edge", "cut point", 0, KNIFE_GUIDE, KNIFE_ACROSS)],
    ],
}


def main():
    for task, stages in COSTS.items():
        result = []
        for i, stage in enumerate(stages, 1):
            entries = []
            for j, (title, moving, target, dz, orientation, seed) in enumerate(stage, 1):
                name = f"stage_{i}_subgoal_constraint{j}"
                offset = f" + [0, 0, {dz}]" if dz else ""
                source = f'def {name}():\n    """{title}."""\n'
                source += f'    part = get_point_cloud("{moving}")\n'
                source += f'    target = get_point_cloud("{target}"){offset}\n'
                source += '    position_cost = 100 * np.linalg.norm(part - target) ** 2\n'
                if orientation == PEN_GUIDE:
                    source += ('    pen_axis = get_point_cloud("pen axis")\n'
                               '    opening_normal = get_point_cloud("cup normal")\n'
                               '    # The pen axis must be perpendicular to the cup-opening plane.\n'
                               '    perpendicularity_cost = np.linalg.norm(pen_axis - opening_normal) ** 2\n')
                elif orientation:
                    source += f'    orientation_cost = {orientation}\n'
                angular_cost = ' + perpendicularity_cost' if orientation == PEN_GUIDE else (' + orientation_cost' if orientation else '')
                source += '    return position_cost' + angular_cost
                entries.append({"name": name, "title": title, "source": source, "seed": seed})
            result.append(entries)
        fixture = {"id": task, **FIXTURES[task]}
        directory = DEST / task
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "costs.json").write_text(json.dumps({"fixture": fixture, "costs": result}, indent=2) + "\n")
        (directory / "costs.py").write_text("import numpy as np\n\n\n" +
            "\n\n\n".join(entry["source"] for stage in result for entry in stage) + "\n")


if __name__ == "__main__":
    main()
