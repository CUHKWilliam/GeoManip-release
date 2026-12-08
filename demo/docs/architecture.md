# Execution architecture

Each task has a staged manifest. The controller owns one active run and propagates its AbortSignal to media and the Python Worker. Switching tasks cancels the run before changing the scene. The Worker runs one request at a time. Cancelling a request terminates the worker so a running SciPy call cannot report results into the next run.

A stage progresses through the following phases.

1. Load RGB and part masks for the task. Show recorded SAM proposals and the annotated-overlap ranking. Meta-World also shows its registered instance mask and executes the published part refinement on the captured input.
2. Evaluate the task's Python objective. The browser searches a reconstructed fixture for OmniGibson subgoals. For Meta-World, it evaluates the released objective along captured poses and refines within the sampled interval.
3. Run the extracted GeoManip waypoint solver and the appropriate simulator runner's interpolation function. The Worker streams candidate paths for inspection. The controller only starts execution once a valid solution returns.
4. Play the relevant interval of recorded RGB and use the media timestamp to advance the 3D trajectory. The stage's solved path remains fixed during execution. A paused or stalled clip stops trajectory advancement with it. The player downloads the selected clip at Run, seeks while the video is hidden, and checks the seek position before exposing the first frame. This also works on static hosts that ignore Range requests.

The pen stages explicitly model the pen axis as perpendicular to the cup-opening plane. The squared norm of the difference between the directed pen axis and the opening normal preserves both alignment and tip direction. The solver applies this term while reorienting, positioning, and inserting the pen.

The app starts with the task catalog and compact manifests. SAM weights are only used by offline asset generation. The app fetches footage when a Run is requested and loads NumPy and SciPy into the Worker on demand. Third-party graphics and typography assets are local. The optional local Pyodide build verifies all runtime file hashes before serving them.
