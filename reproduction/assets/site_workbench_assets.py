"""Package registered Meta-World masks and rerun SAM on the paper's OmniGibson RGB."""
import json
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from layout import ASSETS, INPUTS
from site_omni_frames import ORIGIN, TASKS
from site_fridge_parts import part_layer

DEST = ASSETS / "workbench"
SIZE = 480
COLORS = [(66, 212, 246), (199, 251, 111), (247, 174, 115)]
OMNI_PARTS = {
    "pen": [
        ("Pen body", [(132, 329), (194, 341), (199, 349), (191, 352), (132, 339)]),
        ("Cup opening", [(220, 329), (226, 321), (246, 316), (267, 321), (276, 330),
                        (271, 340), (250, 345), (229, 340)]),
    ],
    "typing": [
        ("Keyboard face", [(0, 296), (55, 273), (395, 332), (398, 454), (0, 347)]),
        ("H key", [(217, 324), (236, 328), (231, 338), (212, 334)]),
        ("I key", [(172, 326), (192, 330), (185, 340), (165, 336)]),
    ],
    "carrot": [
        ("Knife blade", [(181, 320), (189, 326), (175, 348), (127, 400), (122, 395), (141, 365)]),
        ("Carrot body", [(37, 440), (55, 436), (179, 435), (195, 439), (200, 448),
                         (189, 461), (152, 465), (39, 456)]),
    ],
}
OMNI_STAGES = {
    "pen": [0, 2.45, 6.10, 10.10, 12.20],
    "typing": [0, 2.55, 4.45, 5.35, 5.85],
    "carrot": [0, 3.60, 4.70, 6.10, 11.30],
}
META_STAGES = {
    "shelf-place": ["Grasp the blue cube", "Align the cube above the shelf", "Release the cube"],
    "button-top": ["Close the gripper", "Align with the button normal", "Press down", "Open the gripper"],
    "button-side": ["Close the gripper", "Align with the button normal", "Press laterally", "Open the gripper"],
    "handle-press": ["Approach and grasp the handle", "Move toward the handle", "Release the handle"],
}


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def square(image):
    image = image.convert("RGB")
    image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    result = Image.new("RGB", (SIZE, SIZE), "#091219")
    result.paste(image, ((SIZE - image.width) // 2, (SIZE - image.height) // 2))
    return result


def video_frame(source, time):
    for timestamp in (time, max(0, time - .035)):
        data = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", f"{timestamp:.3f}", "-i", str(source),
                                        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-threads", "1", "-"])
        if data:
            return square(Image.open(BytesIO(data)))
    raise RuntimeError(f"No RGB frame for {source} at {time:.3f} s")


def timelines(directory, source, boundaries):
    records = {}
    stages = []
    for first, last in zip(boundaries, boundaries[1:]):
        frames = []
        for progress in (0, .33, .67, 1):
            time = round(first + (last - first) * progress, 3)
            if time not in records:
                name = f"motion-{len(records)}.webp"
                video_frame(source, time).save(directory / name, quality=82)
                records[time] = f"workbench/{directory.name}/{name}"
            frames.append({"progress": progress, "time": time, "asset": records[time]})
        stages.append(frames)
    return stages


def polygon(points):
    mask = Image.new("1", (SIZE, SIZE))
    ImageDraw.Draw(mask).polygon(points, fill=1)
    return np.asarray(mask, dtype=bool)


def pair_image(rgb, mask):
    overlay = rgb.copy()
    overlay[mask, 0] = np.minimum(255, rgb[mask, 0].astype(int) + 128)
    binary = np.repeat((mask[..., None] * 255).astype(np.uint8), 3, axis=2)
    return Image.fromarray(np.hstack((overlay, binary)))


def save_pair(directory, name, rgb, mask):
    full = pair_image(rgb, mask)
    full.thumbnail((420, 300))
    full.save(directory / f"{name}.webp", quality=86)
    full.thumbnail((148, 148))
    full.save(directory / f"{name}-thumb.webp", quality=82)
    return f"workbench/{directory.name}/{name}.webp"


def sam_parts(predictor, directory, rgb, parts, prefix=""):
    result = []
    for index, (label, points) in enumerate(parts):
        annotation = points if isinstance(points, np.ndarray) else polygon(points)
        ys, xs = np.where(annotation)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        border = max(16, int(max(x1 - x0, y1 - y0) * .10))
        left, top = max(0, x0 - border), max(0, y0 - border)
        right, bottom = min(SIZE, x1 + border + 1), min(SIZE, y1 + border + 1)
        crop = np.s_[top:bottom, left:right]
        predictor.set_image(np.ascontiguousarray(rgb[crop]))
        masks = []
        # The tiny lettering and thin tools benefit from multiple actual SAM box prompts.
        for pad in (2, 7, 13):
            box = np.clip([x0 - left - pad, y0 - top - pad, x1 - left + pad, y1 - top + pad],
                          0, [right - left - 1, bottom - top - 1] * 2)
            proposals, _, _ = predictor.predict(box=box, multimask_output=True)
            for proposal in proposals:
                if proposal.any() and not any(np.array_equal(proposal, prior) for prior in masks):
                    masks.append(proposal)
        scores = [np.count_nonzero(m & annotation[crop]) / np.count_nonzero(m | annotation[crop]) for m in masks]
        selected = int(np.argmax(scores))
        print(directory.name, label, len(masks), round(scores[selected], 3), flush=True)
        candidates = [{"id": i, "score": round(float(score), 6),
                       "image": save_pair(directory, f"{prefix}part-{index}-{i}", rgb[crop], mask)}
                      for i, (mask, score) in enumerate(zip(masks, scores))]
        mapped = np.zeros((SIZE, SIZE), dtype=np.uint8)
        # Low-overlap output remains inspectable. Use the registered annotation
        # for the part overlay when SAM cannot isolate the requested part.
        manual = scores[selected] < .40
        mapped[crop] = annotation[crop] if manual else masks[selected]
        name = f"{prefix}selected-{index}.png"
        Image.fromarray(part_layer(mapped, COLORS[index])).save(directory / name)
        result.append({"label": label, "selected": selected, "candidates": candidates,
                       "overlay": f"workbench/{directory.name}/{name}", "manual": bool(manual)})
    return result


def decode(runs):
    data = np.zeros(320 * 240, dtype=np.uint8)
    for start, size in runs:
        data[start:start + size] = 1
    return data.reshape(240, 320)


def square_mask(mask):
    img = Image.fromarray(mask)
    width, height = img.size
    height = round(SIZE * height / width)
    out = Image.new("L", (SIZE, SIZE))
    out.paste(img.resize((SIZE, height), Image.Resampling.NEAREST), (0, (SIZE - height) // 2))
    return np.asarray(out)


def meta_task(task, titles, predictor=None):
    source = INPUTS / "metaworld" / task
    data = json.loads((source / "data.json").read_text())
    trace = json.loads((source / "trace.json").read_text())
    video = ASSETS / f"{task}.mp4"
    directory = DEST / task
    directory.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(square(Image.open(source / "sensor.png")))
    Image.fromarray(rgb).save(directory / "perception.webp", quality=89)
    parts = []
    for i, part in enumerate(data["parts"]):
        raw = square_mask(decode(part["raw"])) > 0
        selected = square_mask(decode(part["selected"]))
        name = f"selected-{i}.png"
        Image.fromarray(part_layer(selected, COLORS[i])).save(directory / name)
        raw_overlay = f"raw-{i}.png"
        Image.fromarray(part_layer(raw.astype(np.uint8), COLORS[i])).save(directory / raw_overlay)
        raw_name = save_pair(directory, f"instance-{i}", rgb, raw)
        parts.append({"label": part["name"].removeprefix("the "),
                      "image": raw_name, "overlay": f"workbench/{task}/{name}",
                      "rawOverlay": f"workbench/{task}/{raw_overlay}",
                      "runs": part["selected"], "pixels": part["selectedPixels"],
                      "file": part["file"], "source": part["source"]})
    if predictor:
        annotations = [(part["label"], square_mask(decode(original["selected"])) > 0)
                       for part, original in zip(parts, data["parts"])]
        sam = sam_parts(predictor, directory, rgb, annotations, prefix="sam-")
        for registered, proposal in zip(parts, sam):
            registered.update({key: proposal[key] for key in ("candidates", "selected")})
            registered["samOverlay"] = proposal["overlay"]
            registered["samManual"] = proposal["manual"]
    fps = trace["fps"]
    frames = trace["frames"]
    starts = [0] + [next(i for i, row in enumerate(frames) if row[0] == s)
                    for s in range(2, len(titles) + 1)]
    boundaries = [i / fps for i in starts] + [(len(frames) - 1) / fps]
    motion = timelines(directory, video, boundaries)
    stages = []
    for i, (name, stage) in enumerate(zip(titles, data["stages"])):
        last = starts[i + 1] - 1 if i + 1 < len(starts) else len(frames) - 1
        sample = [frames[int(j)][1] for j in np.linspace(starts[i], last, 16)]
        stages.append({"title": name, "at": boundaries[i], "motion": motion[i],
                       "record": {key: stage[key] for key in ("functions", "current", "moving", "snapshots")},
                       "action": stage.get("action"), "measured": sample})
    cloud = trace["points"][::3]
    palette = trace["colors"][::3]
    write_json(directory / "task.json", {"platform": "meta", "case": data["case"], "perception": {
        "asset": f"workbench/{task}/perception.webp", "parts": parts},
        "fixture": {"id": task, "start": [*frames[0][1], 0, 0, 0, 1],
                    "cloud": cloud, "colors": palette}, "stages": stages})


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--group", choices=("omni", "meta"), required=True)
    args = parser.parse_args()
    predictor = None
    if args.checkpoint:
        from segment_anything import SamPredictor, sam_model_registry
        predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=args.checkpoint).to(args.device))
    if args.group == "meta":
        for task, stages in META_STAGES.items():
            meta_task(task, stages, predictor)
        return
    if not predictor:
        parser.error("--checkpoint is required for OmniGibson SAM")
    for task, parts in OMNI_PARTS.items():
        directory = DEST / task
        directory.mkdir(parents=True, exist_ok=True)
        reference = f"omni-frames/{task}-1.webp"
        rgb = np.asarray(Image.open(ASSETS / reference).convert("RGB"))
        recorded = sam_parts(predictor, directory, rgb, parts)
        video = args.video_dir / TASKS[task][0] if args.video_dir else directory / "motion.mp4"
        motion = timelines(directory, video, OMNI_STAGES[task])
        write_json(directory / "vision.json", {"perception": {"asset": reference, "time": TASKS[task][1][0],
                          "parts": recorded}, "motion": motion})


if __name__ == "__main__":
    main()
