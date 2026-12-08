# GeoManip

GeoManip formulates manipulation tasks as geometric relations between object parts and optimizes robot trajectories against the resulting costs.

[Paper](https://arxiv.org/abs/2501.09783) · [Project page](https://geoconstraintmanip.github.io/)

## Browser demo

The workbench covers four OmniGibson and four Meta-World tasks. Run steps through recorded segmentation proposals, Python cost functions, live waypoint optimization, and 3D execution synchronized to the reference RGB.

With Node.js 20+ and Python 3.10+, run from the repository root.

```sh
npm --prefix demo ci
npm --prefix demo run dev
```

Open [OmniGibson](http://127.0.0.1:8765/#omnigibson) or [Meta-World](http://127.0.0.1:8765/#studio). See the [demo README](demo/README.md) for a self-hosted Pyodide build and test commands.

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

The [reproduction guide](reproduction/README.md) covers the four verified native Meta-World trials through `metaworld_experiment/cached_runner.py` and the offline SAM and asset builders. The browser workbench solves the task geometry with reconstructed OmniGibson fixtures and captured Meta-World geometry. Native OmniGibson replay requires the original task scene definitions and generated caches.

See the [source and asset notices](NOTICE.md) for attribution and redistribution terms.
