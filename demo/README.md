# GeoManip Demo Studio

An executable browser companion to [GeoManip](https://arxiv.org/abs/2501.09783). Explore eight tasks across OmniGibson, Meta-World, and the FANUC Isaac Sim pour. Each Run shows segmentation candidates, the selected geometry, executable constraint code, a live waypoint solve, and the reference RGB synchronized to the displayed path.

## Run locally

Use Node.js 20 or newer and Python 3.10 or newer. Run the following commands from the `demo/` directory. Open the URL printed by the server in Chrome with H.264 video and WebGL support.

```bash
npm ci
npm run dev
```

Open [OmniGibson](http://127.0.0.1:8765/#omnigibson) or [Meta-World](http://127.0.0.1:8765/#studio), select a task, and press **Run all stages**. The default build uses pinned Pyodide on jsDelivr. For a self-hosted build without browser CDN requests:

```bash
python3 tools/fetch_pyodide.py
GEOMANIP_RUNTIME=local npm run build
npm run serve
```

The FANUC demo uses the saved subgoals from `physx_attempt_16`. It re-solves the TCP path with the same GeoManip bundle, then plays the matching Isaac Sim footage through returning the cup to the table, releasing it, and retracting the gripper. The packaged [FANUC inputs and provenance](public/assets/workbench/fanuc-pour/task.json) record the original objective, saved path, source hashes, and measured water transfer.

Deploy the generated `dist/` directory on a static server. Use HTTP or HTTPS and return the correct content types for JavaScript, WebAssembly and video. The source tree contains no hosting account configuration.

## Code map

| Path | Responsibility |
| --- | --- |
| `src/app/` | Task catalog, manifests, stage lifecycle, and run controller |
| `src/views/` | Segmentation cards, syntax highlighting, 3D view, and RGB clock |
| `src/compute/` | Worker transport, timeout, cancellation, and Pyodide loading |
| `src/python/` | Mask, subgoal, and released waypoint-solver adapters |
| `public/assets/` | Runtime data, recorded RGB, and task inputs |
| `../reproduction/` | Asset regeneration, capture inputs, and native Meta-World replay |
| `tests/` | Asset checks, numerical regression tests, and Chrome end-to-end tests |

## Verify

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
npm run check
npm run test:native
python tools/fetch_pyodide.py
GEOMANIP_RUNTIME=local npm run test:browser
```

The browser suite uses installed Google Chrome. Install it before running the suite, using `npx playwright install chrome` on a supported CI runner if needed. The tests cover all eight runs, the execution clock, task cancellation, candidate-menu restoration, narrow layout, and the pen's perpendicularity constraint.

## Scope and attribution

The browser executes the waypoint solver and 3D demonstration. The camera images are reference recordings. OmniGibson browser tasks use reconstructed geometry because the pinned release lacks the task-specific scene/cache pairs. Meta-World uses registered MuJoCo captures and released cost functions within the captured workspace. Native replay is available for the six documented Meta-World cases. A completed browser Run measures the interactive pipeline and does not enter the paper's benchmark.

See [architecture](docs/architecture.md), [reproduction](../reproduction/README.md), [provenance and notices](../NOTICE.md), and [verification](docs/verification.md).
