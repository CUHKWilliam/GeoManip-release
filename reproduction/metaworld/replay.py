"""Execute one published Meta-World constraint program on a fresh reset."""

import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
from metaworld_experiment.cached_runner import CachedTaskRunner

SOURCE = Path(os.environ.get("GEOMANIP_UPSTREAM", Path(__file__).resolve().parents[2])).resolve()
REFERENCE_RELEASE = "34e5c859534bbf93e777f73483e99416ee559566"
TASKS = {
    "assembly": "assembly",
    "basketball": "basketball",
    "button_press_side": "button-press",
    "button_press_topdown": "button-press-topdown",
    "handle_press": "handle-press",
    "shelf-place": "shelf-place",
}
CAMERAS = ("corner", "corner2", "corner3", "corner_front")
REFERENCES = Path(__file__).resolve().parents[1] / "inputs" / "metaworld"
REFERENCE_METRICS = (
    "program_sha256", "control_steps", "success_steps", "success_ever", "success_at_last_step",
)


def source_commit():
    """Report the checkout used for the replay when Git metadata is available."""
    if not (SOURCE / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"],
        check=False, capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--camera", choices=CAMERAS, default="corner")
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--record-camera", choices=CAMERAS)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--check-reference", action="store_true", help="Compare with the bundled reference trial")
    parser.add_argument("--inspect", action="store_true", help="Capture masks and optimizer evaluations")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    case = f"{args.task}_{args.camera}_{args.seed}"
    program = SOURCE / "vlm_query" / case
    if not (program / "metadata.json").is_file():
        parser.error(f"Release has no program for {case}")
    reference = None
    if args.check_reference:
        path = REFERENCES / f"{case}.result.json"
        if not path.is_file():
            parser.error(f"No reference metrics for {case}")
        reference = json.loads(path.read_text())
    output = (args.output / case).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = SOURCE / "metaworld_experiment/configs/config.yaml"
    random.seed(args.seed)
    np.random.seed(args.seed)
    executor = CachedTaskRunner(config)
    executor.camera = args.camera
    executor.resolution = (320, 240)
    env_name = f"{TASKS[args.task]}-v2-goal-observable"
    env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[env_name](seed=args.seed)
    executor.env = env
    env.env_name = env_name
    env.camera = args.camera
    env.record_camera = None if args.no_video else (args.record_camera or args.camera)
    env.record_resolution = (960, 720)
    env.step_metrics = []
    env.replay_trace = []
    env.replay_stage = 0
    try:
        env.reset()
        for _ in range(10):
            env.sim.forward()
        initial_hand = env.get_endeff_pos().tolist()
        control_dt = env.dt
        if args.inspect:
            from inspection_capture import InspectionCapture

            capture = InspectionCapture(executor, output, program)
            final_stage_success, horizon_exceeded = capture.capture(
                lambda: executor.execute(program, seed=args.seed)
            )
        else:
            final_stage_success, horizon_exceeded = executor.execute(program, seed=args.seed)
        success_steps = [step for step, (success, _) in enumerate(env.step_metrics, 1)
                         if success]
        video = None
        if not args.no_video:
            video = output / "rollout.mp4"
            with imageio.get_writer(
                video, fps=30, codec="libx264", pixelformat="yuv420p",
                ffmpeg_params=["-crf", "17", "-movflags", "+faststart"],
            ) as writer:
                for frame in env.video_cache:
                    writer.append_data(frame)
        if env.replay_trace:
            scene = env.replay_scene_points
            visible = (
                np.isfinite(scene).all(axis=1)
                & (np.abs(scene[:, 0]) < 0.72)
                & (scene[:, 1] > 0.18) & (scene[:, 1] < 1.05)
                & (scene[:, 2] > -0.07) & (scene[:, 2] < 0.76)
            )
            trace = {
                "fps": 30,
                "points": np.round(scene[visible], 3).tolist(),
                "colors": env.replay_scene_colors[visible].tolist(),
                "frames": [
                    [stage, np.round(hand, 4).tolist(), np.round(obj, 4).tolist(), success]
                    for stage, hand, obj, success in env.replay_trace
                ],
            }
            (output / "trace.json").write_text(json.dumps(trace, separators=(",", ":")))
        metrics = {
            "release": REFERENCE_RELEASE,
            "source_commit": source_commit(),
            "case": case,
            "environment": env_name,
            "seed": args.seed,
            "planning_camera": args.camera,
            "record_camera": env.record_camera,
            "program_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(program.glob("stage_*_constraints.txt"))
            },
            "perception": "MuJoCo instance masks and depth",
            "constraints": "published cached VLM stage programs",
            "initial_hand_xyz_m": initial_hand,
            "control_dt_s": control_dt,
            "control_steps": env.curr_path_length,
            "video_frames": len(env.video_cache),
            "success_steps": success_steps,
            "success_ever": bool(success_steps),
            "success_at_last_step": bool(env.step_metrics and env.step_metrics[-1][0]),
            "executor_return_success": bool(final_stage_success),
            "horizon_exceeded": bool(horizon_exceeded),
            "final_object_to_target_m": env.step_metrics[-1][1] if env.step_metrics else None,
            "video": video.name if video else None,
        }
        mismatches = []
        if reference is not None:
            mismatches = [name for name in REFERENCE_METRICS if metrics[name] != reference[name]]
            metrics["reference_matched"] = not mismatches
        (output / "result.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics), flush=True)
        if mismatches:
            raise SystemExit(f"{case} differs from the reference in {', '.join(mismatches)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
