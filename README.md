# GeoManip

GeoManip formulates manipulation tasks as geometric relations between object parts and optimizes robot trajectories against the resulting costs.

[Paper](https://arxiv.org/abs/2501.09783) · [Project page](https://geoconstraintmanip.github.io/) · [Follow-up: SEAM (CVPR 2026)](https://github.com/CUHKWilliam/SEAM-release)

## Quick start

Install [Git](https://git-scm.com/downloads), [Node.js](https://nodejs.org/en/download) with npm
(version 20 or newer), [Python](https://www.python.org/downloads/) 3.10 or newer, and
[Google Chrome](https://www.google.com/chrome/). On Ubuntu 22.04, install Git and Python
with `sudo apt-get install git python3 python3-venv`. Confirm the tools are on your path
with `git --version`, `node --version`, `npm --version`, and `python3 --version`.

Clone the release branch and start the workbench.

```sh
git clone --branch release/geomanip-demo https://github.com/CUHKWilliam/GeoManip-release.git
cd GeoManip-release
./run.sh demo
```

Open [the local studio](http://127.0.0.1:8765/), select a task, and press **Run**.
The browser examples use the bundled geometry and programs and need no API keys or
simulator installation. The default build fetches the pinned Pyodide runtime on the
first solve. The [self-hosted option](demo/README.md#run-locally) prepares those files
in advance.

Run the commands below from the checkout root.

| Command | Result |
| --- | --- |
| `./run.sh demo` | Build and start the eight-task workbench. Open [OmniGibson](http://127.0.0.1:8765/#omnigibson) or [Meta-World](http://127.0.0.1:8765/#studio). |
| `./run.sh check` | Check the shared Python code, asset references, and numerical solver regressions. |
| `./run.sh verify` | Run the checks and the full Chrome suite with the checksum-verified Pyodide runtime. |
| `./run.sh metaworld` | Prepare the native runtime, replay six reference tasks, and compare their constraint hashes, control steps, and success history. |
| `./run.sh metaworld --record` | Record native RGB and measured traces for all six reference trials. |
| `./run.sh metaworld shelf-place --inspect` | Replay a single task with RGB, measured trace, and optimizer inspection data. |

The browser commands require Node.js 20+ and Python 3.10+. The Chrome suite uses an installed Google Chrome. For native replay, follow the [Linux environment installation](reproduction/README.md#native-meta-world-replay). See the [demo README](demo/README.md) for separate build and test commands.

## Repository layout

| Path | Contents |
| --- | --- |
| `geomanip/` | Shared geometry, stage-program loading, and VLM prompt helpers |
| `geometry_parser.py`, `constraint_generation.py` | Geometry extraction and constraint generation |
| `subgoal_solver.py`, `path_solver.py` | Numerical subgoal and path solvers |
| `omnigibson_experiment/`, `metaworld_experiment/` | Simulator adapters and task runners |
| `vlm_query/`, `segm_prompts/` | Cached programs and prompt examples |
| `demo/` | Browser source, reference media, build tools and tests |
| `reproduction/` | Asset generation and native Meta-World replay using this checkout |

## Simulation reproduction

The [reproduction guide](reproduction/README.md) covers six verified native Meta-World trials through `metaworld_experiment/cached_runner.py` and the offline SAM and asset builders. The browser workbench solves the task geometry with reconstructed OmniGibson fixtures and captured Meta-World geometry. Native OmniGibson replay requires the original task scene definitions and generated caches.

See the [verification report](demo/docs/verification.md) for per-task results and the [source and asset notices](NOTICE.md) for attribution and redistribution terms.

## Follow-up work: SEAM (CVPR 2026)

**[SEAM: Rethinking Intermediate Representation for VLM-based Robot Manipulation](https://github.com/CUHKWilliam/SEAM-release)** ([Project page & Studio](https://cuhkwilliam.github.io/seam/) · [Paper](https://arxiv.org/abs/2511.19315)) builds directly on GeoManip's geometric-constraint formulation. Instead of generating low-level keypoint code from scratch per task, SEAM introduces a compositional intermediate vocabulary (`get_axis`, `get_plane`, `move_cost`, `parallel_cost`, `rotate_cost`, …) paired with retrieval-augmented few-shot part segmentation, and uses the same modular repository and simulation-verification workflow.
