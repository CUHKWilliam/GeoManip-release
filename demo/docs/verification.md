# Release candidate verification

The browser companion was checked in an isolated copy with a fresh npm install and Python environment. The host ran Linux, Node.js 20.20.2, Python 3.12.11, and Chrome 143.0.7499.192. The tests used NumPy 2.0.2, SciPy 1.14.1, and the checksum-verified Pyodide 0.27.7 files. The release workflow runs the same check, native Python tests, and Chrome suite.

## Browser and numerical checks

- The asset checker resolved references for all eight tasks. JavaScript unit tests covered the synchronized clock and Worker cancellation.
- Python tests ran the supplied cost programs and the waypoint solver on the eight tasks. Pen stages 2–4 ended with the directed pen axis aligned with the cup-opening normal. The 65° fridge case reached the target hinge angle with less than 5 mm radius error along the solved path.
- All nine Chrome tests passed, covering eight task pipelines and a mobile task-switch test. The suite checked recorded SAM proposals and RGB during execution, and checked cancellation, candidate-menu restoration, and overflow at 375 px. A targeted fridge assertion sampled the opening interval from its first visible frames. This caught a seek back to zero on a static server that returned HTTP 200 for Range requests. The corrected player starts with a seekable local copy of the selected clip, then verifies the seek before it exposes the video.
- The selected clip is under 1 MB for each task and downloads only when Run starts. The optional self-hosted Pyodide files total 36.5 MB before transport compression and load on the first solve. These are payload sizes. Loading time and 3D frame rate depend on the device and connection.

## Reproduction checks

The default asset regeneration completed with FFmpeg 4.4.2 and the pinned release checkout. Asset and JavaScript checks passed on the regenerated output. The optional SAM rebuild also passed with the official ViT-B checkpoint, PyTorch 2.7.0 and torchvision 0.22.0 on CUDA 12.8. It produced nine fridge proposals with a 0.903 IoU for the winning door mask and regenerated proposals for each of the seven other tasks.

The Meta-World native smoke test used the installed MuJoCo 2.1 runtime, GeoManip release `34e5c859534bbf93e777f73483e99416ee559566`, and planning camera `corner`. All four trials matched the bundled cache program hashes, number of control steps, and success step indices. Final object-to-target distance differed by at most 0.016 mm.

| Meta-World trial | Seed | Control steps | Success during run | Success on final step |
| --- | ---: | ---: | --- | --- |
| Shelf placement | 0 | 221 | Yes | Yes |
| Button press, top-down | 0 | 132 | Yes | Yes |
| Button press, side | 1 | 143 | Yes | Yes |
| Handle press | 0 | 174 | Yes | No |

The handle success flag cleared after release, as in the reference capture. The shelf trial was also rerun with native rendering and produced 221 decodable frames at 960 × 720. Native OmniGibson replay remains dependent on the original scene and task cache files. The browser checks use the documented reconstruction.

## GeoManip release branch integration

Clean worktrees of `d4697f1` passed all nine Chrome checks, the JavaScript and Python suites, and both asset regeneration modes. The regenerated Python excerpts, waypoint bundle, and Pen constraint code matched the committed versions. Both asset regeneration and native replay used the GeoManip checkout containing this demo.

The native bootstrap prepared a fresh overlay with the installed MuJoCo and Python dependencies. It replayed the four trials above with matching cache hashes, control step counts, and success step indices. The shelf replay also wrote a 221-frame 960 × 720 RGB video and its matching measured trace.

## Python source refactor

Clean worktrees of `9f07d18` passed the shared stage-program tests, the browser Python tests, all nine Chrome checks, and regeneration of the source bundles. The four native Meta-World replays used the checked-in runner and solvers with a fresh vendor-only overlay. Each matched the reference constraint hashes, control step counts, and success-step indices. The shelf run with `--inspect` also saved all three stages, a 221-frame trace, and a 960 × 720 RGB video.

The original solver imports now resolve the shared geometry and stage-program modules without loading Torch, Open3D, or the OpenAI client. A cached program loaded through the constraint generator without using a VLM. Live VLM and native OmniGibson execution were outside this validation.

## One-command task coverage

`./run.sh verify` passed all nine Chrome cases from a clean worktree. Eight cases followed all 30 demo stages in order. Each stage with a recorded execution interval showed RGB during execution. The ninth case exercised narrow layout and task switching. The Python replay suite also checked the 45°, 55°, 60°, 65° and 70° fridge targets.

`./run.sh metaworld` replayed one seeded case for each of the six [paper tasks](https://arxiv.org/html/2501.09783v1). The command confirmed cached constraint hashes, control steps, and the exact success history. Assembly and basketball references were recorded after the native geometry fixes and reproduced in a second run from a clean checkout.

| Native Meta-World task | Planning camera | Seed | Control steps | First successful step | Final-step success |
| --- | --- | ---: | ---: | ---: | --- |
| Shelf placement | corner | 0 | 221 | 191 | Yes |
| Button press, top-down | corner | 0 | 132 | 102 | Yes |
| Button press, side | corner | 1 | 143 | 113 | Yes |
| Handle press | corner | 0 | 174 | 105 | No |
| Assembly | corner | 0 | 227 | 206 | Yes |
| Basketball | corner | 0 | 280 | 250 | No |

Handle and basketball both met the simulator's success condition during execution. The benchmark success rates in the paper use multiple camera views and seeds.

The original OmniGibson scene configs and cached task programs are absent from the public code checkout. Each reconstructed browser task completed. Native tests require these inputs from the original experiments.

| OmniGibson task | Browser | Native scene | Native cache |
| --- | --- | --- | --- |
| Open fridge | 4 stages passed | `configs/og_scene_file_fridge.json` | `vlm_query/fridge/` |
| Insert pen | 4 stages passed | `configs/og_scene_file_pen.json` | `vlm_query/pen-4/` |
| Type “hi” | 4 stages passed | `configs/og_scene_file_computer-keyboard.json` | `vlm_query/computer-keyboard-2/` |
| Cut carrot | 4 stages passed | `configs/og_scene_file_carrot.json` | `vlm_query/carrot-6/` |

The fridge runner also references `configs/config_fridge.yaml`. The other three reference `configs/config.yaml`.

## Native RGB recording

`./run.sh metaworld --record` ran all six trials from a clean checkout of `ef58f6d`. The videos decoded as H.264 at 960 × 720 and 30 fps. For each trial, decoded frames, measured trace frames, and native control steps had the same count. The trace success flags matched the success-step indices in the native metrics.

| Trial | Decoded frames |
| --- | ---: |
| Shelf placement | 221 |
| Button press, top-down | 132 |
| Button press, side | 143 |
| Handle press | 174 |
| Assembly | 227 |
| Basketball | 280 |
