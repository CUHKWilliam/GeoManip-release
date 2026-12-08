# Reproduce the demo

Run the commands below from the GeoManip repository root. The asset builder and native replay read programs from this checkout. The browser workbench can use the bundled data without installing simulator or vision packages.

## Rebuild the reference data

The packaged captures include RGB-D-derived part masks and geometry, the recorded Meta-World world-frame traces, and GeoManip constraint provenance. The source of each scene and credential-free runtime is described in the [notices](../NOTICE.md).

With FFmpeg installed, set up the asset-generation environment.

```bash
python3 -m venv reproduction/.venv
. reproduction/.venv/bin/activate
python -m pip install -r reproduction/assets/requirements.txt
python reproduction/assets/rebuild.py
npm --prefix demo run check
```

Set `GEOMANIP_UPSTREAM` to regenerate from an alternate compatible checkout. The rebuild writes to `demo/public/assets/` and refreshes the Python excerpts, solver bundle, reconstructed costs, and reference stills. It preserves the bundled SAM proposals by default. Different FFmpeg and OpenCV builds can change low-level encoding or mask edges. The bundled assets supply the verification baseline.

For a SAM regeneration, install compatible PyTorch and the official Segment Anything package in the asset environment. Use its [official ViT-B weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) and pass their path as `--sam-checkpoint`. The checkpoint used by this demo has SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`. The default device is CUDA. Use `--device cpu` for a slower run.

## Native Meta-World replay

From the repository root, `./run.sh metaworld` prepares the runtime and runs the six reference cases. The command exits with an error if a cache hash, control step count, or success history differs. Metrics are written to `reproduction/output/replay/`. Use `./run.sh metaworld --record` to rerun the six trials with RGB and measured traces in `reproduction/output/recorded/`. To record one trial instead, run `./run.sh metaworld shelf-place --inspect`.

Use Linux x86-64 with Python 3.10 for the packaged MuJoCo 2.1 binary. On Ubuntu 22.04, install the system dependencies from an account with package-install permissions.

```bash
sudo apt-get update
sudo apt-get install git curl ca-certificates build-essential patch ffmpeg \
  python3.10 python3.10-dev python3.10-venv \
  libgl1-mesa-dev libglew-dev libglu1-mesa-dev libosmesa6-dev libglfw3
```

From the release checkout, install the pinned Python packages and run a first trial.

```bash
GEOMANIP_PYTHON=python3.10 ./run.sh metaworld shelf-place --inspect
```

On its first run, the command downloads MuJoCo 2.1, creates the Python environment, and applies the package's Meta-World overlay under `reproduction/runtime/`. It executes the checked-in solver and cached programs and saves the metrics, RGB video, and optimizer inspection data under `reproduction/output/replay/`. The [reference results](../demo/docs/verification.md#one-command-task-coverage) list 221 control steps for this shelf trial.

Run `./run.sh metaworld` to compare all six trials to the bundled references. A successful comparison prints `All six native trials matched the reference.` For direct control over individual trials, use the same bootstrap and runner as follows.

```bash
GEOMANIP_PYTHON=python3.10 reproduction/metaworld/setup.sh
reproduction/metaworld/run.sh shelf-place --seed 0 --output reproduction/output/replay
reproduction/metaworld/run.sh button_press_topdown --seed 0 --output reproduction/output/replay
reproduction/metaworld/run.sh button_press_side --seed 1 --output reproduction/output/replay
reproduction/metaworld/run.sh handle_press --seed 0 --output reproduction/output/replay
reproduction/metaworld/run.sh assembly --seed 0 --output reproduction/output/replay
reproduction/metaworld/run.sh basketball --seed 0 --output reproduction/output/replay
```

Each run records the source commit when Git metadata is available. It writes the constraint hashes and success metrics. With recording enabled, it also writes a measured trace and the rendered video. Use `--no-video` for a metrics-only run. `--inspect` also records the solver and perception inputs. The handle can satisfy the success flag during contact and return after release.

The OmniGibson section uses reconstructable fixtures and original reference video. Native OmniGibson replay would require the task-specific scene definitions and generated caches, which are absent from the pinned release.
