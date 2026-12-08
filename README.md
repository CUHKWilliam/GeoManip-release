# GeoManip

GeoManip formulates manipulation tasks as geometric relations between object parts and optimizes robot trajectories against the resulting costs.

[Paper](https://arxiv.org/abs/2501.09783) · [Project page](https://geoconstraintmanip.github.io/)

## Quick start

Check out the release branch, then run the commands below from its root.

```sh
git clone --branch release/geomanip-demo https://github.com/CUHKWilliam/GeoManip-release.git
cd GeoManip-release
```

| Command | Result |
| --- | --- |
| `./run.sh demo` | Build and start the eight-task workbench. Open [OmniGibson](http://127.0.0.1:8765/#omnigibson) or [Meta-World](http://127.0.0.1:8765/#studio). |
| `./run.sh check` | Check the shared Python code, asset references, and numerical solver regressions. |
| `./run.sh verify` | Run the checks and the full Chrome suite with the checksum-verified Pyodide runtime. |
| `./run.sh metaworld` | Prepare the native runtime, replay six reference tasks, and compare their constraint hashes, control steps, and success history. |
| `./run.sh metaworld --record` | Record native RGB and measured traces for all six reference trials. |
| `./run.sh metaworld shelf-place --inspect` | Replay a single task with RGB, measured trace, and optimizer inspection data. |

The browser commands require Node.js 20+ and Python 3.10+. The Chrome suite uses an installed Google Chrome. Native replay requires the [Linux and MuJoCo prerequisites](reproduction/README.md#native-meta-world-replay). See the [demo README](demo/README.md) for separate build and test commands.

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
