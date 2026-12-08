"""Recreate GeoManip's SAM candidate pairs on the fridge's published RGB."""

import argparse
import json

import numpy as np
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from site_fridge_parts import DEST, KEYFRAMES, RIGHT_EDGE, part_layer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=("vit_h", "vit_b"), default="vit_h")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    frame = json.loads((DEST / "keyframes.json").read_text())["closed"]
    left, top, right, bottom = frame["objectBox"]
    bounds = np.s_[top:bottom, left:right]
    rgb = np.asarray(Image.open(DEST.parent / frame["source"]).convert("RGB"))[bounds].copy()
    door = np.asarray(Image.open(DEST / "closed-door.png"))[bounds][..., 3] > 0
    handle = np.asarray(Image.open(DEST / "closed-handle.png"))[bounds][..., 3] > 0
    model = sam_model_registry[args.model](checkpoint=args.checkpoint).to(args.device)
    thresholds = {"stability_score_thresh": .90} if args.model == "vit_b" else {}
    generator = SamAutomaticMaskGenerator(model, **thresholds)
    candidates = [entry["segmentation"] for entry in generator.generate(rgb)
                  if entry["area"] > 10 and entry["area"] / door.size > .01]
    if not candidates:
        raise RuntimeError("SAM returned no candidate masks after GeoManip's area filter.")

    directory = DEST / "sam"
    directory.mkdir(exist_ok=True)
    records = []
    for index, mask in enumerate(candidates):
        highlight = rgb.astype(np.float32)
        highlight[mask, 0] += 127.5
        binary = np.repeat((mask[..., None] * 255).astype(np.uint8), 3, axis=2)
        pair = np.hstack((np.clip(highlight, 0, 255).astype(np.uint8), binary))
        pair_image = Image.fromarray(pair)
        pair_image.save(directory / f"candidate-{index}.webp", lossless=True, method=6)
        pair_image.thumbnail((148, 148))
        pair_image.save(directory / f"candidate-thumb-{index}.webp", quality=82)
        door_iou = np.count_nonzero(mask & door) / np.count_nonzero(mask | door)
        handle_iou = np.count_nonzero(mask & handle) / np.count_nonzero(mask | handle)
        records.append({"index": index, "doorIoU": round(door_iou, 4), "handleIoU": round(handle_iou, 4)})

    selected = max(records, key=lambda record: record["doorIoU"])["index"]
    if records[selected]["doorIoU"] < .75:
        raise RuntimeError("No SAM candidate matched the fridge door closely enough.")
    selected_handle = max(records, key=lambda record: record["handleIoU"])["index"]
    alternative = max((record for record in records if record["index"] not in (selected, selected_handle)),
                      key=lambda record: record["doorIoU"])["index"]
    layers = {}
    for part, index, color in (
        ("door", selected, (66, 212, 246)),
        ("handle", selected_handle, (199, 251, 111)),
        ("alternative", alternative, (224, 157, 197)),
    ):
        full_mask = np.zeros(frame["size"][::-1], dtype=np.uint8)
        full_mask[bounds] = candidates[index]
        layers[part] = full_mask
        Image.fromarray(part_layer(full_mask, color)).save(directory / f"selected-{part}.png")
    selected_door = layers["door"]
    span = KEYFRAMES["closed"]["door"]
    first_row, last_row = span[1][1], span[2][1]
    hinge_input = np.zeros_like(selected_door)
    hinge_input[first_row:last_row + 1] = selected_door[first_row:last_row + 1]
    # Where the gripper covers the seam, the visible mask edge follows the
    # gripper silhouette. Omit those rows from the hinge program's input.
    occluded_rows = [y for _, y in KEYFRAMES["closed"]["occluder"]]
    hinge_input[min(occluded_rows) - 2:max(occluded_rows) + 3] = 0
    scope = {"np": np}
    exec(RIGHT_EDGE.read_text(), scope)
    hinge = scope["segment_object"](hinge_input).astype(np.uint8)
    edges = np.flatnonzero(np.diff(np.r_[False, hinge_input.astype(bool).ravel(), False]))
    runs = [[int(a), int(b - a)] for a, b in edges.reshape(-1, 2)]
    Image.fromarray(part_layer(hinge, (247, 174, 115))).save(directory / "selected-hinge.png")
    (directory / "candidates.json").write_text(json.dumps({
        "model": "ViT-H" if args.model == "vit_h" else "ViT-B", "thresholds": thresholds, "selected": selected,
        "count": len(records), "cropSize": [rgb.shape[1], rgb.shape[0]], "candidates": records,
        "selectedHandle": selected_handle, "alternative": alternative,
        "hingeDoorRuns": runs, "hingePixels": int(hinge.sum()),
    }, indent=2) + "\n")
    print(f"SAM kept {len(records)} candidates. Closest door mask: {selected} (IoU {records[selected]['doorIoU']:.3f})")


if __name__ == "__main__":
    main()
