import { createPythonClient } from "../compute/python-client.js?v=6";
import { bindStageCode, showPython } from "../views/code-view.js";
import { compareFridgeProposals, drawHingeResult, focusFridgeParts, followExecutionVideo, graspCostInput,
  hingeSegmentationInput, preloadExecutionVideo, rankProposals, revealFridgeMask, revealWorkbenchMask,
  restoreExecutionRGB, setPlaybackActive, showExecutedBoundary, showFridgeExecutionFrame, showWorkbenchSensor } from "../views/perception-view.js?v=8";

const $ = (id) => document.getElementById(id);
const evaluate = createPythonClient();
const runBar = $("omni-run-bar");
const runReadout = $("omni-run-readout");
const runStage = $("omni-run-stage");
const runActivity = $("omni-run-activity");
const runElapsed = $("omni-run-elapsed");
const runButton = $("fridge-trace-play");
const stageStrip = $("omni-stages");
const output = $("fridge-trace-output");
const status = $("fridge-trace-status");
const code = $("fridge-trace-code");
const grid = code.closest(".omni-grid");
const optimizer = $("fridge-optimizer-view");
const viewport = $("fridge-path-viewport");
const review = $("fridge-path-review");
const trialInput = $("fridge-path-trial");
const targetInput = $("fridge-target-angle");
const progress = $("fridge-trace-steps");
const execution = $("fridge-execution");
const executionProgress = $("fridge-execution-progress");
const initialWorld = { pose: [.57, .28, .55, 0, 0, 0, 1], angle: 0, closing: 0 };
const connection = navigator.connection;
const defer3D = connection?.saveData || ["slow-2g", "2g"].includes(connection?.effectiveType);
let stage;
let stages;
let presentStage;
let openingFrames = [];
let workbench;
let sources;
let repository;
let activeRun;
let elapsedTimer;
let shownSource;
let lineIndex;
let activeBlock;
let optimizerView;
let optimizerModule;
let lastModel;
let resolvedPlan;
let world = initialWorld;
const results = new Map();
function updateStageCompletion() {
  for (const [index, button] of [...stageStrip.children].entries()) {
    button.toggleAttribute("data-complete", results.has(stages[index]));
  }
}

function setProgress(index) {
  for (const [i, step] of [...progress.children].entries()) {
    step.toggleAttribute("data-done", i < index);
    if (i === index) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  }
}

function reportActivity(message, summary = message) {
  status.value = message;
  if (runActivity.textContent !== summary) runActivity.textContent = summary;
}

function showLine(key, number) {
  const entry = sources[key];
  const block = entry?.blocks?.find(({ first, last }) => number >= first && number <= last);
  if (!block) return;
  if (shownSource === key && lineIndex === number && activeBlock === block) return block;
  if (shownSource !== key) {
    shownSource = key;
    lineIndex = 0;
    activeBlock = undefined;
    $("fridge-trace-source").textContent = entry.title;
    $("fridge-trace-link").href = entry.url ?? `${repository}${entry.file}#L${entry.line}`;
    code.replaceChildren(...stageCode(key).split("\n").map((text, index) => {
      const row = document.createElement("span");
      row.className = "trace-line";
      const number = document.createElement("span");
      number.className = "line-no";
      number.textContent = (entry.line ?? 1) + index;
      number.setAttribute("aria-hidden", "true");
      const content = document.createElement("span");
      showPython(content, text || " ");
      row.append(number, content);
      return row;
    }));
  }
  lineIndex = number;
  code.querySelector("[data-current-line]")?.removeAttribute("data-current-line");
  if (grid.hasAttribute("data-segmenting")) code.children[number - 1].setAttribute("data-current-line", "");
  if (activeBlock === block) return;
  if (activeBlock) {
    for (let i = activeBlock.first - 1; i < activeBlock.last; i++) {
      code.children[i].removeAttribute("data-active-block");
      code.children[i].removeAttribute("data-block-edge");
    }
  }
  activeBlock = block;
  const firstRow = code.children[block.first - 1];
  const lastRow = code.children[block.last - 1];
  firstRow.dataset.blockEdge = "first";
  lastRow.dataset.blockEdge = "last";
  for (let i = block.first - 1; i < block.last; i++) code.children[i].setAttribute("data-active-block", "");
  $("fridge-trace-block").textContent = block.title;
  $("fridge-trace-range").textContent = `Lines ${(entry.line ?? 1) + block.first - 1}–${(entry.line ?? 1) + block.last - 1}`;
  fitActiveBlock();
  return block;
}

function stageNumber() {
  return stage.codeStage ?? stages.indexOf(stage) + 1;
}

function stageCode(key) {
  return bindStageCode(sources[key].source, stageNumber());
}

function fitActiveBlock() {
  if (!activeBlock || output.hidden) return;
  const first = code.children[activeBlock.first - 1];
  const last = code.children[activeBlock.last - 1];
  const height = `${Math.min(288, last.offsetTop + last.offsetHeight - first.offsetTop + 14)}px`;
  if (code.style.minHeight !== height) code.style.minHeight = height;
  code.scrollTop = first.offsetTop - code.offsetTop - 6;
}

let traceWidth;
new ResizeObserver(([entry]) => {
  if (entry.contentRect.width === traceWidth) return;
  traceWidth = entry.contentRect.width;
  fitActiveBlock();
}).observe(output);

function showStatement(key, fragment) {
  showLine(key, sources[key].source.split("\n").findIndex((row) => row.includes(fragment)) + 1);
}

let pendingPaint;
function paint(model = {}) {
  const orientationGuide = stages.indexOf(stage) > 0;
  lastModel = { ...world, fixture: workbench?.fixture, orientationGuide, ...model };
  if (!optimizerView || pendingPaint !== undefined) return;
  pendingPaint = requestAnimationFrame(() => {
    pendingPaint = undefined;
    optimizerView.show(lastModel);
  });
}

export function load3D() {
  if (optimizerModule) return optimizerModule;
  $("fridge-3d-message").textContent = "Loading 3D view…";
  optimizerModule = import("../views/trajectory-view.js?v=15").then(({ createOptimizerView }) => {
    optimizerView = createOptimizerView(viewport);
    $("fridge-3d-message").hidden = true;
    if (stage && lastModel) optimizerView.show(lastModel);
  }).catch(() => {
    $("fridge-3d-message").textContent = "3D view unavailable. Enable WebGL to inspect the path.";
  });
  return optimizerModule;
}

if (defer3D) $("fridge-3d-message").textContent = "3D loads when you run the demo.";
else {
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    load3D();
  }, { rootMargin: "100px" });
  observer.observe(viewport);
}

function showPathReview(plan) {
  resolvedPlan = plan;
  review.hidden = plan.trials.length === 0;
  trialInput.max = Math.max(0, plan.trials.length - 1);
  trialInput.value = trialInput.max;
  $("fridge-path-iteration").value = "";
}

function startPose() {
  return workbench ? { pose: workbench.fixture.start, angle: 0, closing: 0 } : initialWorld;
}

function setStage(phase, startWorld = startPose()) {
  stage = phase;
  world = startWorld;
  $("fridge-trace").hidden = !stage;
  runBar.hidden = !stage;
  runButton.hidden = !stage;
  runButton.disabled = !sources;
  optimizer.hidden = !stage;
  for (const item of optimizer.querySelectorAll("[data-pen-legend]")) {
    item.hidden = workbench?.fixture.id !== "pen" || stages.indexOf(stage) <= 0;
  }
  targetInput.parentElement.hidden = Boolean(workbench);
  $("fridge-path-note").hidden = !stage;
  output.hidden = true;
  review.hidden = true;
  execution.hidden = true;
  delete status.dataset.error;
  resolvedPlan = undefined;
  const labels = phase?.close ? ["Pre-grasp pose", "Close command"] : phase?.hold ? ["Open pose"] :
    workbench?.platform === "fanuc" ? ["Original subgoal", "Live path solve", "Isaac Sim recording"] :
      ["Part geometry", "Geometric cost", "Live path solve", "Follow solved path"];
  if (phase?.gripAt !== undefined) labels.push(phase.action === "release" ? "Release command" : "Close command");
  progress.replaceChildren(...labels.map((name) => {
    const step = document.createElement("li");
    step.textContent = name;
    return step;
  }));
  if (stage) {
    status.value = "Run all stages to solve and play the complete sequence.";
    paint();
  }
}

function finishRun(run) {
  if (activeRun !== run) return;
  setSegmentation(false);
  setPlaybackActive(false);
  activeRun = undefined;
  clearInterval(elapsedTimer);
  runBar.removeAttribute("data-running");
  targetInput.disabled = false;
  runButton.textContent = "Run all stages";
}

function setSegmentation(active) {
  grid.toggleAttribute("data-segmenting", active);
  if (!active) code.querySelector("[data-current-line]")?.removeAttribute("data-current-line");
}

function stopRun() {
  if (!activeRun) return;
  activeRun.abort();
  finishRun(activeRun);
  runStage.textContent = `Stopped · Stage ${stages.indexOf(stage) + 1} of ${stages.length}`;
  reportActivity("Analysis stopped.", "");
}

export function configureRun(phases, index, availableSources, urls, updateStage, frames = [], taskWorkbench) {
  stopRun();
  if (stages !== phases) {
    runReadout.hidden = true;
    results.clear();
  }
  stages = phases;
  sources = availableSources;
  repository = urls;
  presentStage = updateStage;
  openingFrames = frames;
  workbench = taskWorkbench;
  updateStageCompletion();
  const phase = phases[index];
  const saved = results.get(phase);
  const latest = phases[results.size - 1];
  const completed = saved ? phase : latest;
  setStage(phase, (saved ?? results.get(latest))?.after);
  if (completed?.motion) void showExecutedBoundary(completed.motion.at(-1));
  if (!saved) return;
  output.hidden = false;
  showLine(saved.source, saved.line);
  status.value = saved.status;
  paint(saved.model);
  setProgress(progress.children.length);
  if (saved.plan) showPathReview(saved.plan);
  if (saved.plan) showWaypoint(saved.plan.solution.length, saved.plan.solution.length);
}

function traceLine({ key, line }) {
  const part = showLine(key, line)?.part;
  if (part) {
    focusFridgeParts(part, key === "hinge_mask" ? "hinge" : undefined);
    paint({ ...lastModel, focus: part });
  }
}

function showWaypoint(index, count) {
  execution.hidden = false;
  executionProgress.max = count;
  executionProgress.value = index;
  $("fridge-execution-step").textContent = `Waypoint ${index} / ${count}`;
}

function animateMotion(duration, signal, draw) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    let frame;
    let previous;
    let elapsed = 0;
    const cancel = () => {
      cancelAnimationFrame(frame);
      reject(signal.reason);
    };
    signal.addEventListener("abort", cancel, { once: true });
    function advance(now) {
      // Do not jump ahead if the tab was paused, or if frames were missed.
      elapsed = Math.min(duration, elapsed + Math.min(now - (previous ?? now), 50));
      previous = now;
      draw(elapsed);
      if (elapsed < duration) {
        frame = requestAnimationFrame(advance);
      } else {
        signal.removeEventListener("abort", cancel);
        resolve();
      }
    }
    frame = requestAnimationFrame(advance);
  });
}

async function followPath(plan, signal, opensDoor, angle, closing = world.closing) {
  if (!optimizerView) reportActivity("Loading the 3D view…");
  await load3D();
  signal.throwIfAborted();
  const poses = plan.solution;
  const fanucMotion = workbench?.fixture.fanucScene?.stages[stage.id];
  const times = fanucMotion?.times ?? [0];
  // The released process_path supplies poses without timestamps. Pace the
  // browser view by translation and orientation change when no drive timing was recorded.
  for (let i = 1; !fanucMotion && i < poses.length; i++) {
    const a = poses[i - 1];
    const b = poses[i];
    const distance = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const dot = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6];
    const radians = 2 * Math.acos(Math.min(1, Math.abs(dot)));
    times.push(times.at(-1) + Math.max(150, 1000 * distance / .19, 1000 * radians / .95));
  }
  const duration = times.at(-1);
  let segment = 0;
  let previousWaypoint = 0;
  let rgbIndex = -1;
  function showMotion(elapsed, recordingTime = elapsed) {
    while (segment < poses.length - 2 && elapsed >= times[segment + 1]) segment++;
    const remaining = times[segment + 1] - times[segment];
    const position = remaining ? segment + Math.max(0, elapsed - times[segment]) / remaining : 0;
    const reached = elapsed === duration ? poses.length : segment + 1;
    if (previousWaypoint !== reached) {
      previousWaypoint = reached;
      showWaypoint(reached, poses.length);
      reportActivity(`Following the solved path · waypoint ${reached} of ${poses.length}`,
        "Executing the solved path…");
    }
    const cursor = elapsed === duration ? 1 : position / Math.max(1, poses.length - 1);
    if (opensDoor && !stage.interval) {
      const next = openingFrames.findLastIndex(({ progress }) => progress <= cursor);
      if (next >= 0 && next !== rgbIndex) {
        rgbIndex = next;
        showFridgeExecutionFrame(openingFrames[rgbIndex]);
      }
    }
    paint({ solution: plan, cursor, followHinge: opensDoor,
      ...(fanucMotion && { fanucPose: { stage: stage.id, elapsed: recordingTime } }),
      closing: cursor > .8 ? closing : world.closing });
  }
  showMotion(0);
  const motion = workbench ? [stage.motion[0].time, stage.gripAt ?? stage.motion.at(-1).time] : stage.interval;
  if (motion && motion[1] > motion[0]) {
    reportActivity("Preparing synchronized RGB…");
    // Report the first waypoint again when the clip is ready to play.
    previousWaypoint = 0;
    // Some recordings hold the endpoint after the arm has stopped.
    const span = motion[1] - motion[0];
    const activeSpan = (stage.pathEndAt ?? motion[1]) - motion[0];
    const playbackDuration = fanucMotion ? span * 1000 : duration || 450;
    const scale = duration ? duration / playbackDuration * span / activeSpan : 1;
    const draw = fanucMotion ? (elapsed) => showMotion(Math.min(duration, elapsed), elapsed) :
      scale === 1 ? showMotion : (elapsed) => showMotion(Math.min(duration, elapsed * scale));
    await followExecutionVideo(workbench?.video ?? "fridge/motion.mp4", ...motion, playbackDuration, signal, draw,
      workbench?.maxPlaybackRate);
  } else if (duration) await animateMotion(duration, signal, showMotion);
  world = { ...world, pose: poses.at(-1).slice(0, 7), angle, closing,
    ...(fanucMotion && { fanucPose: { stage: stage.id, elapsed: Infinity } }) };
  paint({ solution: plan });
}

async function inspectWorkbenchParts(run) {
  const { signal } = run;
  setSegmentation(true);
  try {
    showWorkbenchSensor();
    for (const part of workbench.perception.parts) {
      if (part.candidates) {
        showStatement("parser", "masks_dict = self.mask_generator.generate");
        reportActivity(`Recorded SAM box prompts · ${part.label}`, `Comparing mask proposals · ${part.label}`);
        await rankProposals(part.candidates, part.label, part.selected, signal, animateMotion, () => {
          showStatement("parser", "reply1 = query_vlm_model");
          status.value = "Demo ranks candidates by annotated IoU. The released workflow queries a VLM.";
        });
        showStatement(workbench.platform === "meta" ? "mw_register" : "segment", "mask = self.segment(");
        if (part.samOverlay && !part.samManual) {
          reportActivity("Selected SAM proposal. The recorded planner uses its registered instance mask.",
            `Revealing the selected mask · ${part.label}`);
          await revealWorkbenchMask({ ...part, label: `SAM · ${part.label}`, overlay: part.samOverlay }, signal, animateMotion);
        }
      }
      if (part.program) {
        showStatement("mw_register", "mask = self.segment(");
        reportActivity(`Recorded MuJoCo instance mask · ${part.label}`, `Showing the instance mask · ${part.label}`);
        await revealWorkbenchMask({ ...part, overlay: part.rawOverlay }, signal, animateMotion);
        showLine(part.program.key, 1);
        reportActivity(`Refining the mask in Python · ${part.label}`);
        const result = await evaluate({ type: "mask", source: part.source, width: 320, height: 240,
          runs: part.runs }, { signal });
        if (result.pixels !== part.pixels) throw new Error(`Refinement differed from the captured ${part.label} mask.`);
        status.value = `Released part program · ${result.pixels} pixels`;
      }
      await revealWorkbenchMask(part, signal, animateMotion);
    }
  } finally {
    if (activeRun === run) setSegmentation(false);
  }
}

async function actuateGripper(closing, signal, plan) {
  const start = world.closing;
  const duration = 320;
  const placement = !closing && workbench.fixture.id === "pen" ? { penPlacement: world.pose } : {};
  const model = plan ? { solution: plan, cursor: 1, ...placement } : placement;
  const lastTime = stage.motion.at(-1).time;
  const motionDuration = stage.gripDuration ? duration * stage.gripDuration / (lastTime - stage.gripAt) : duration;
  reportActivity(closing ? "Closing the gripper…" : "Opening the gripper…");
  const draw = (elapsed) => {
    const fraction = Math.min(1, elapsed / motionDuration);
    paint({ ...model, closing: start + (closing - start) * fraction });
  };
  if (stage.gripAt !== undefined) {
    setProgress(4);
    await followExecutionVideo(workbench.video, stage.gripAt, lastTime, duration, signal, draw, workbench.maxPlaybackRate);
  } else {
    await animateMotion(duration, signal, draw);
  }
  world = { ...world, closing, ...placement };
  paint(model);
}

async function analyzeWorkbenchStage(run) {
  const { signal } = run;
  if (stageNumber() === 1) {
    await inspectWorkbenchParts(run);
    signal.throwIfAborted();
    restoreExecutionRGB();
  }
  const reconstructed = workbench.platform === "omni";
  if (stage.action === "close") await actuateGripper(1, signal);
  let start = world.pose;
  let plan;
  let result;
  for (const program of stage.programs) {
    setProgress(1);
    showLine(program.key, 1);
    const evaluatingCost = `Evaluating ${program.name} in Python…`;
    reportActivity(evaluatingCost, "Evaluating geometric constraints…");
    result = await evaluate({ type: "workbench-goal", platform: workbench.platform,
      fixture: workbench.fixture, record: stage.record && { ...stage.record, action: stage.action },
      measured: stage.measured, start, program }, {
      signal,
      onProgress: ({ phase }) => {
        if (phase === "loading-scipy") reportActivity("Loading the browser solver for the first run…");
        if (phase === "solving") reportActivity(evaluatingCost, "Evaluating geometric constraints…");
      },
    });
    signal.throwIfAborted();
    setProgress(2);
    showStatement("path_solver", "opt_result = minimize");
    reportActivity(`Subgoal cost ${result.value.toFixed(4)} · solving waypoints…`, "Solving waypoints…");
    const leg = await evaluate({ type: "workbench-path", stage: "workbench", platform: workbench.platform, start, goal: result.goal,
      parts: stage.record?.snapshots.latest, moving: stage.record?.moving,
      pathSource: stage.pathProgram?.source, pathName: stage.pathProgram?.name }, {
      signal,
      onProgress: ({ candidate, phase }) => {
        if (phase === "loading-scipy") reportActivity("Loading the browser solver for the first run…");
        if (phase === "solving") reportActivity("Solving waypoints…");
        if (!candidate) return;
        if (stage.pathProgram) showLine(stage.pathProgram.key, 1);
        else showStatement("path_obj", "poses_quat, num_poses =");
        paint({ trial: candidate });
        status.value = `Solving live · evaluation ${candidate.index} · cost ${candidate.cost.toFixed(4)}`;
      },
    });
    signal.throwIfAborted();
    if (!leg.accepted) throw new Error("The waypoint solver rejected this stage.");
    plan = plan ? { ...leg,
      totalEvaluations: plan.totalEvaluations + leg.totalEvaluations,
      trials: [...plan.trials, ...leg.trials],
      solution: [...plan.solution, ...leg.solution.slice(1)],
      waypoints: [...plan.waypoints, ...leg.waypoints.slice(1)],
    } : leg;
    start = leg.solution.at(-1).slice(0, 7);
  }
  const closing = stage.action === "grasp" ? 1 : stage.action === "release" ? 0 : world.closing;
  setProgress(3);
  if (workbench.platform === "meta") showStatement("mw_interpolation", "dense_path = spline_interpolate_poses");
  else showStatement("queue", "self.env.execute_action(next_action");
  await followPath(plan, signal, false, 0, reconstructed ? world.closing : closing);
  if (reconstructed && world.closing !== closing) {
    await actuateGripper(closing, signal, plan);
  }
  reportActivity("Updating the final RGB frame…");
  await showExecutedBoundary(stage.motion.at(-1), signal, workbench.keepExecutionFrame);
  signal.throwIfAborted();
  setProgress(progress.children.length);
  showPathReview(plan);
  status.value = `Solved live · ${plan.totalEvaluations} path evaluations · subgoal cost ${result.value.toFixed(4)}` +
    `\nReached all ${plan.solution.length} waypoints with synchronized RGB.`;
}

async function analyzeFanucStage(signal) {
  showLine(stage.code[0], 1);
  reportActivity("Reading the subgoal from the original FANUC solve…");
  setProgress(1);
  const plan = await evaluate({ type: "workbench-path", stage: "workbench", platform: "omni",
    start: stage.planStart, goal: stage.planGoal }, {
    signal,
    onProgress: ({ phase, candidate }) => {
      if (phase === "loading-scipy") reportActivity("Loading the GeoManip planner…");
      if (phase === "solving") {
        showStatement("path_solver", "opt_result = minimize");
        reportActivity("Solving FANUC TCP waypoints…");
      }
      if (candidate) paint({ trial: candidate });
    },
  });
  signal.throwIfAborted();
  const matches = plan.solution.length === stage.expectedPath.length && plan.solution.every((pose, index) => {
    const expected = stage.expectedPath[index];
    const orientationDot = pose.slice(3, 7).reduce((sum, value, axis) => sum + value * expected[axis + 3], 0);
    return Math.abs(orientationDot) > .99999 &&
      pose.slice(0, 3).every((value, axis) => Math.abs(value - expected[axis]) < .0001);
  });
  if (!plan.accepted || !matches) throw new Error("The GeoManip path could not be reproduced from the saved FANUC poses.");
  setProgress(2);
  await followPath(plan, signal, false, 0);
  await showExecutedBoundary(stage.motion.at(-1), signal, true);
  signal.throwIfAborted();
  setProgress(progress.children.length);
  showPathReview(plan);
  status.value = `Reproduced ${plan.solution.length} TCP waypoints from the original FANUC plan.\nRGB from the matching Isaac Sim run.`;
}

async function analyzeStage(run, plans, targetAngle) {
  const signal = run.signal;
  output.hidden = false;
  setProgress(0);
  if (workbench?.platform === "fanuc") return analyzeFanucStage(signal);
  if (workbench) return analyzeWorkbenchStage(run);
  if (stage.close) {
    showStatement("grasp_action", "self.env.get_gripper_close_action()");
    if (!optimizerView) reportActivity("Loading the 3D view…");
    await load3D();
    signal.throwIfAborted();
    reportActivity("Closing the fingers across the handle at the reached pose…", "Closing the gripper…");
    setProgress(1);
    await followExecutionVideo("fridge/motion.mp4", ...stage.interval, 460, signal,
      (elapsed) => paint({ closing: elapsed / 460, focus: "handle" }));
    world = { ...world, closing: 1 };
    paint({ focus: "handle" });
    status.value = "Closed across the handle.";
    setProgress(2);
    return;
  }
  if (stage.hold) {
    showStatement("execute", "self.env.sleep(2.0)");
    paint({ solution: plans.open });
    status.value = `Final door pose · ${world.angle}° · maximum sampled radius error ${(plans.open.maxError * 1000).toFixed(2)} mm.`;
    setProgress(1);
    return;
  }

  const grasp = stage.geometry === "grasp";
  setSegmentation(true);
  try {
    showStatement("segment", "mask = self.segment(");
    if (grasp) {
      for (const [part, target] of [["door", "door panel"], ["handle", "handle"]]) {
        showStatement("parser", "masks_dict = self.mask_generator.generate");
        reportActivity(`Recorded SAM proposals · target: ${target}`, `Comparing mask proposals · ${target}`);
        await compareFridgeProposals(part, signal, animateMotion, () => {
          showStatement("parser", "reply1 = query_vlm_model");
          status.value = `Released VLM selection step · demo ranks each proposal by IoU with the annotated ${target}.`;
        });
        showStatement("segment", "mask = self.segment(");
        reportActivity(`Revealing the selected ${target} mask`);
        await revealFridgeMask(part, signal, animateMotion);
      }
    } else {
      for (const { asset } of openingFrames) {
        const image = new Image();
        image.src = `assets/${asset}`;
      }
      reportActivity("Segmenting the hinge · using the selected door mask", "Finding the hinge…");
      const input = await hingeSegmentationInput(sources.hinge_mask.source);
      await revealFridgeMask("door", signal, animateMotion);
      reportActivity("Extracting the hinge edge in Python…");
      const mask = await evaluate(input, { signal, onProgress: ({ key, line }) => showLine(key, line) });
      signal.throwIfAborted();
      showStatement("hinge_mask", "mask_output[i, rightmost_index] = True");
      reportActivity(`Revealing the hinge mask · ${mask.pixels} pixels`, "Revealing the hinge mask…");
      await drawHingeResult(mask, signal, animateMotion);
      paint({ focus: "hinge" });
    }
    signal.throwIfAborted();
    showStatement("segment", "pts = self.mask_to_pcs(");
    await new Promise(requestAnimationFrame);
    signal.throwIfAborted();
  } finally {
    if (activeRun === run) setSegmentation(false);
  }

  restoreExecutionRGB();
  setProgress(1);
  reportActivity("Evaluating the geometric costs in Python…", "Evaluating geometric constraints…");
  const angles = Array.from(new Set([0, 15, 30, 45, 60, 75, 90, targetAngle])).sort((a, b) => a - b);
  const costInput = grasp ? graspCostInput(sources.fridge_grasp.source) :
    { type: "door-template", source: stageCode("door"), pathSource: stageCode("fridge_hinge_path"),
      stageNumber: stageNumber(), angles, targetAngle, trace: true };
  const score = await evaluate(costInput, { signal, onProgress: (event) => {
    if (event.kind === "line") traceLine(event);
    if (event.kind === "grasp") status.value = `Grasp pose ${event.index} · approach ${event.terms[0].toFixed(3)} · binormal ${event.terms[1].toFixed(3)}`;
    if (event.kind === "angle") {
      paint({ candidateAngle: event.angle, focus: "door" });
      status.value = `Candidate door pose ${event.angle}° · cost ${event.cost.toFixed(4)}`;
    }
  } });
  signal.throwIfAborted();

  setProgress(2);
  showStatement("path_solver", grasp ? "opt_result = dual_annealing" : "opt_result = minimize");
  const angle = grasp ? 0 : angles[score.costs.indexOf(Math.min(...score.costs))];
  const mode = grasp ? "approach" : "open";
  const algorithm = grasp ? "dual annealing" : "SLSQP";
  reportActivity(`Preparing ${algorithm}…`, "Solving waypoints…");
  paint();
  const plan = await evaluate({ type: "fridge-path", stage: mode, candidate: score.candidate,
    start: world.pose, angle, stageNumber: stageNumber(), pathSource: stageCode("fridge_hinge_path") }, {
    signal,
    onProgress: ({ candidate, phase }) => {
      if (phase === "loading-scipy") reportActivity("Loading SciPy for the first path solve…", "Loading the browser solver…");
      if (phase === "solving") reportActivity(`Starting live ${algorithm} in SciPy…`, "Solving waypoints…");
      if (!candidate) return;
      showStatement("path_obj", grasp ? "poses_quat, num_poses =" : "path_constraint_cost += np.clip");
      paint({ trial: candidate });
      status.value = `Solving live · evaluation ${candidate.index}\nCost ${candidate.cost.toFixed(4)} · best ${candidate.best.toFixed(4)}`;
    },
  });
  signal.throwIfAborted();
  if (!plan.accepted) throw new Error(`The live solver rejected the path. Maximum sampled radius error ${(plan.maxError * 1000).toFixed(2)} mm.`);
  plans[mode] = plan;
  showStatement("interpolation", "dense_path = spline_interpolate_poses");
  setProgress(3);
  paint({ solution: plan, cursor: 0 });
  reportActivity(`Path solved · ${plan.solution.length} waypoints ready`);
  await new Promise(requestAnimationFrame);
  signal.throwIfAborted();
  showStatement("queue", "self.env.execute_action(next_action");
  await followPath(plan, signal, !grasp, angle);
  signal.throwIfAborted();
  setProgress(4);
  showPathReview(plan);
  status.value = `Solved live · ${plan.totalEvaluations} objective evaluations · ${plan.seconds.toFixed(2)} s\n` +
    (grasp ? `Pose ${score.best + 1} · approach ${score.costs[score.best][0].toFixed(3)} · binormal ${score.costs[score.best][1].toFixed(3)}` :
      `${angle}° subgoal · maximum sampled radius error ${(plan.maxError * 1000).toFixed(2)} mm`) +
    `\nReached all ${plan.solution.length} waypoints in the 3D view.`;
}

export function prepareSolver(platform, signal) {
  void evaluate({ type: "prepare-solver", platform }, { signal }).catch(() => {
    // A task request retries initialization if the background load fails.
  });
}

async function runStages() {
  if (!stages.length || !sources) return;
  const run = new AbortController();
  activeRun = run;
  prepareSolver(workbench?.platform ?? "omni", run.signal);
  load3D();
  results.clear();
  updateStageCompletion();
  const plans = {};
  const target = Number(targetInput.value);
  runButton.textContent = "Stop";
  runBar.setAttribute("data-running", "");
  runReadout.hidden = false;
  const startedAt = performance.now();
  const tick = () => {
    runElapsed.textContent = `${Math.floor((performance.now() - startedAt) / 1000)} s elapsed`;
  };
  tick();
  elapsedTimer = setInterval(tick, 1000);
  targetInput.disabled = true;
  preloadExecutionVideo(workbench?.video ?? "fridge/motion.mp4", run.signal);
  setPlaybackActive(true);
  const studio = runBar.closest(".studio-section");
  const singleScreen = matchMedia("(min-width: 1024px) and (min-height: 640px)").matches;
  (singleScreen ? studio : runBar).scrollIntoView({ block: "start" });
  try {
    for (let index = 0; index < stages.length; index++) {
      const phase = stages[index];
      const before = index ? results.get(stages[index - 1]).after : startPose();
      presentStage(index, index === 0);
      setStage(phase, before);
      runStage.textContent = `Running · Stage ${index + 1} of ${stages.length} · ${phase.title}`;
      reportActivity("Preparing the stage…");
      await analyzeStage(run, plans, target);
      run.signal.throwIfAborted();
      status.value = `Stage ${index + 1} of ${stages.length} complete.\n${status.value}`;
      results.set(phase, { source: shownSource, line: lineIndex, plan: resolvedPlan,
        before, after: world, model: lastModel, status: status.value });
      runActivity.textContent = "Stage complete.";
      updateStageCompletion();
      // Yield once so the completed stage is painted before advancing.
      await new Promise(requestAnimationFrame);
      run.signal.throwIfAborted();
    }
    const completed = `Completed ${stages.length} stages.`;
    runStage.textContent = completed;
    reportActivity(`${completed}\n${status.value}`, "");
  } catch (error) {
    if (!run.signal.aborted) {
      console.error("Workbench run stopped", error);
      status.dataset.error = "";
      runStage.textContent = `Stage ${stages.indexOf(stage) + 1} of ${stages.length}`;
      reportActivity(`Run stopped · ${String(error.message).trim().split("\n").at(-1)}`);
    }
  } finally {
    finishRun(run);
  }
}

runButton.addEventListener("click", () => {
  if (activeRun) stopRun();
  else void runStages();
});

$("fridge-view-reset").addEventListener("click", () => optimizerView?.reset());
trialInput.addEventListener("input", () => {
  if (!resolvedPlan || activeRun) return;
  const trial = resolvedPlan.trials[Number(trialInput.value)];
  execution.hidden = true;
  paint({ ...results.get(stage).before, trial });
  $("fridge-path-iteration").value = `${trial.index} / ${resolvedPlan.totalEvaluations}`;
  status.value = `This run · evaluation ${trial.index} · cost ${trial.cost.toFixed(4)}`;
});
$("fridge-path-solved").addEventListener("click", () => {
  if (!resolvedPlan || activeRun) return;
  const saved = results.get(stage);
  paint(saved.model);
  showWaypoint(resolvedPlan.solution.length, resolvedPlan.solution.length);
  $("fridge-path-iteration").value = "";
  status.value = saved.status;
});
