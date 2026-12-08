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
