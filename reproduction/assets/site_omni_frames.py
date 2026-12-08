"""Publish still references for each stage of the paper's OmniGibson footage."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from layout import ASSETS

ORIGIN = "https://geoconstraintmanip.github.io/video/"
TASKS = {
    "fridge": ("open_fridge.mp4", [0.40, 1.50, 3.70, 4.60]),
    "pen": ("put_pen_into_black_cup2.mp4", [0.70, 3.60, 6.80, 9.40]),
    "typing": ("type_hi.mp4", [1.00, 3.35, 4.90, 5.85]),
    "carrot": ("cut_carrot.mp4", [1.80, 4.60, 6.15, 7.30]),
}
SHARED = {("fridge", 0): "fridge/closed-rgb.webp", ("fridge", 2): "fridge/open-rgb.webp"}
FRIDGE_OPENING = [(0, 1.50, "omni-frames/fridge-2.webp"),
                  (.24, 3.05, "omni-frames/fridge-opening-1.webp"),
                  (.44, 3.25, "omni-frames/fridge-opening-2.webp"),
                  (.67, 3.45, "omni-frames/fridge-opening-3.webp"),
                  (1, 3.70, "fridge/open-rgb.webp")]


def local_clip(task):
    root = ASSETS / "fridge" if task == "fridge" else ASSETS / "workbench" / task
    return root / "motion.mp4"


def extract_frame(source, time, path):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(time),
                    "-i", source, "-frames:v", "1", "-c:v", "libwebp", "-quality", "91",
                    str(path)], check=True, timeout=45)


def opening_frames(source=None):
    source = str(local_clip("fridge")) if source is None else source
    for progress, time, asset in FRIDGE_OPENING:
        if 0 < progress < 1:
            extract_frame(source, time, ASSETS / asset)
    return [{"progress": progress, "time": time, "asset": asset}
            for progress, time, asset in FRIDGE_OPENING]


def save_frame(task, index, file, time):
    name = SHARED.get((task, index), f"omni-frames/{task}-{index + 1}.webp")
    path = ASSETS / name
    if (task, index) not in SHARED:
        extract_frame(str(local_clip(task)), time, path)
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"RGB frame unavailable for {task} at {time:.2f} s")
    return {"asset": name, "time": time}


def main():
    (ASSETS / "omni-frames").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {task: [pool.submit(save_frame, task, i, file, time) for i, time in enumerate(times)]
                for task, (file, times) in TASKS.items()}
        manifest = {task: [job.result() for job in frames] for task, frames in jobs.items()}
    manifest["fridgeOpening"] = opening_frames()
    (ASSETS / "omni-frames/frames.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
