"""Generate the fridge's annotated footage keyframes and interactive part layers."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


from layout import ASSETS, INPUTS, RELEASE

FRAMES = INPUTS / "fridge"
DEST = ASSETS / "fridge"
RIGHT_EDGE = RELEASE / "vlm_query/open_safe_boxs/program_segm_the-hinge-of-the-safe-box.txt"

KEYFRAMES = {
    "closed": {
        "time": 0.4,
        "frame": "fridge-rgb.png",
        "object_box": [33, 0, 266, 433],
        "door": [(114, 16), (241, 34), (241, 315), (145, 370)],
        "handle": [(134, 190), (143, 188), (163, 194), (169, 265), (164, 270),
                   (140, 261), (138, 247), (151, 244), (147, 209), (136, 206)],
        "occluder": [(205, 205), (225, 197), (245, 192), (245, 224), (225, 227), (218, 216), (205, 217)],
        "axis": [(151, 188), (158, 267)],
    },
    "grip": {
        "time": 1.5,
        "source": "omni-frames/fridge-2.webp",
        "object_box": [52, 11, 247, 414],
        "door": [(112, 16), (241, 34), (241, 315), (144, 370)],
        "handle": [(130, 190), (142, 187), (159, 192), (165, 266), (161, 269),
                   (136, 260), (136, 247), (152, 245), (149, 209), (132, 205)],
        "occluder": [(136, 233), (151, 231), (163, 219), (202, 219), (229, 211),
                     (242, 213), (242, 254), (224, 252), (201, 249), (161, 251), (136, 246)],
        "axis": [(146, 188), (156, 267)],
    },
    "open": {
        "time": 3.7,
        "frame": "fridge-open-rgb.png",
        "object_box": [52, 3, 271, 414],
        "door": [(215, 6), (240, 29), (241, 290), (241, 360), (224, 380), (221, 394), (218, 240)],
        "handle": [(222, 196), (265, 198), (266, 241), (262, 243), (266, 277),
                   (224, 277), (224, 258), (250, 255), (249, 217), (223, 215)],
        "occluder": [(254, 243), (268, 239), (268, 259), (254, 258)],
        "axis": [(255, 194), (255, 277)],
    },
    "hold": {
        "time": 4.6,
        "source": "omni-frames/fridge-4.webp",
        "object_box": [52, 4, 321, 414],
        "door": [(233, 26), (278, 7), (274, 191), (272, 273), (270, 391),
                 (251, 355), (240, 318)],
        "handle": [(274, 197), (313, 194), (316, 199), (315, 260), (311, 270),
                   (274, 274), (274, 255), (297, 253), (295, 216), (274, 217)],
        "occluder": [(307, 237), (321, 228), (325, 243), (315, 252), (308, 252)],
        "axis": [(306, 194), (307, 270)],
    },
}


def polygon(shape, points):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.int32(points)], 1)
    return mask


def refine_handle(rgb, outline, occluder):
    # Manually grounded shape seeds GrabCut, which adjusts the edge on the RGB image.
    bounds = cv2.dilate(outline, np.ones((5, 5), np.uint8))
    core = cv2.erode(outline, np.ones((5, 5), np.uint8))
    labels = np.full(outline.shape, cv2.GC_BGD, np.uint8)
    labels[bounds > 0] = cv2.GC_PR_BGD
    labels[outline > 0] = cv2.GC_PR_FGD
    labels[core > 0] = cv2.GC_FGD
    labels[occluder > 0] = cv2.GC_BGD
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    cv2.grabCut(rgb, labels, None, background, foreground, 3, cv2.GC_INIT_WITH_MASK)
    return ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)


def part_layer(mask, color):
    outline = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    layer = np.zeros((*mask.shape, 4), dtype=np.uint8)
    layer[mask > 0] = (*color, 115)
    layer[outline > 0] = (*color, 255)
    return layer


def main():
    DEST.mkdir(exist_ok=True)
    cv2.setRNGSeed(0)
    assets = {}
    scope = {"np": np}
    exec(RIGHT_EDGE.read_text(), scope)
    for name in ("closed", "open", "grip", "hold"):
        frame = KEYFRAMES[name]
        source = frame.get("source")
        path = DEST.parent / source if source else FRAMES / frame["frame"]
        rgb = np.array(Image.open(path).convert("RGB"))
        rgb_image = Image.fromarray(rgb)
        if not source:
            source = f"fridge/{name}-rgb.webp"
            rgb_image.save(DEST.parent / source, quality=92)
        layers = {}
        occluder = polygon(rgb.shape[:2], frame["occluder"])
        for part, color in (("door", (66, 212, 246)), ("handle", (199, 251, 111)), ("hinge", (247, 174, 115))):
            if part == "hinge":
                # The fridge prompt selects the right edge of the closed door mask.
                if name != "closed":
                    continue
                # Restrict the input to the vertical edge's visible span. At the
                # top and bottom, the door silhouette instead traces slanted seams.
                first_row, last_row = frame["door"][1][1], frame["door"][2][1]
                hinge_input = np.zeros_like(door_mask)
                hinge_input[first_row:last_row + 1] = door_mask[first_row:last_row + 1]
                part_mask = scope["segment_object"](hinge_input).astype(np.uint8)
            else:
                outline = polygon(rgb.shape[:2], frame[part])
                part_mask = refine_handle(rgb, outline, occluder) if part == "handle" else outline & (1 - occluder)
                if part == "door":
                    door_mask = part_mask
            y, x = np.where(part_mask)
            layers[part] = {"box": [int(x.min() - 4), int(y.min() - 4), int(x.max() + 4), int(y.max() + 4)],
                            "pixels": int(part_mask.sum())}
            Image.fromarray(part_layer(part_mask, color)).save(DEST / f"{name}-{part}.png")
        assets[name] = {"time": frame["time"], "source": source, "size": list(rgb_image.size),
                        "objectBox": frame["object_box"], "layers": layers, "axis": frame["axis"]}
        if name == "closed":
            edges = np.flatnonzero(np.diff(np.r_[False, hinge_input.astype(bool).ravel(), False]))
            assets[name]["hingeDoorRuns"] = [[int(a), int(b - a)] for a, b in edges.reshape(-1, 2)]
    (DEST / "keyframes.json").write_text(json.dumps(assets, indent=2) + "\n")


if __name__ == "__main__":
    main()
