import { fridgeConstraints, metaTasks, omniTasks, releaseRepository, repository } from "./task-catalog.js?v=8";
import { bindStageCode, showPython } from "../views/code-view.js";
import { setSegmentationSource, showStagePerception } from "../views/perception-view.js?v=8";
import { configureRun, load3D, prepareSolver } from "./run-controller.js?v=16";
import { loadWorkbench, prepareWorkbench } from "./task-data.js?v=7";

const $ = (id) => document.getElementById(id);
const selector = $("omni-source-select");
let active;
let platform;
let workbench;
let phases = [];
let selection = 0;
let phaseIndex = 0;
let sources;
let frameSources;

function displayTime(seconds) {
  return Number.isFinite(seconds) ? `${seconds.toFixed(2)} s` : "end";
}

function buildStageStrip() {
  const buttons = phases.map((phase, index) => {
    const button = document.createElement("button");
    button.type = "button";
    const time = document.createElement("span");
    time.textContent = `Stage ${index + 1} · ${displayTime(phase.at)}`;
    const title = document.createElement("strong");
    title.textContent = phase.title;
    button.append(time, title);
    button.addEventListener("click", () => showPhase(index));
    return button;
  });
  $("omni-stages").replaceChildren(...buttons);
}

function showStageConstraints(geometry, index) {
  const container = $("fridge-constraints");
  const pen = active.id === "pen" && index > 0;
  const relations = pen ? [
    ["Pen axis ⟂ cup-opening plane", "Align the pen axis with the opening normal. Keep the tip facing into the cup.", "‖pen_axis − opening_normal‖²"],
  ] : fridgeConstraints[geometry];
  container.hidden = !relations;
  if (!relations) return;
  const title = document.createElement("h4");
  title.textContent = "Geometric constraints";
  const grid = document.createElement("div");
  grid.className = "fridge-constraint-grid";
  for (const [relation, reason, formula] of relations) {
    const card = document.createElement("article");
    const name = document.createElement("strong");
    name.textContent = relation;
    const detail = document.createElement("p");
    detail.textContent = reason;
    const cost = document.createElement("code");
    cost.textContent = formula;
    card.append(name, detail, cost);
    grid.append(card);
  }
  container.replaceChildren(title, grid);
}

function showSource() {
  const key = selector.value;
  const entry = sources?.[key];
  if (!entry) return;
  const stage = phases[phaseIndex].codeStage ?? phaseIndex + 1;
  const source = bindStageCode(entry.source, stage);
  $("omni-source-kind").textContent = entry.provenance +
    (source !== entry.source ? ` Function name bound to demo Stage ${stage}.` : "");
  $("omni-source-link").href = entry.url ?? repository + entry.file + "#L" + entry.line;
  $("omni-source-link").textContent = entry.linkText ?? "View source";
  showPython($("omni-code"), source);
  $("omni-code").parentElement.scrollTop = 0;
}

function presentPhase(index, resetRgb = false) {
  phaseIndex = index;
  const phase = phases[index];
  $("omni-stage-time").textContent = `Stage ${index + 1} of ${phases.length}`;
  $("omni-task").textContent = phase.title;
  $("omni-instruction").textContent = active.title;
  $("omni-relation").textContent = phase.note;
  showStageConstraints(phase.close || phase.hold ? null : phase.geometry, index);
  $("omni-code").parentElement.classList.toggle("fridge-stage-code", active.id === "fridge");
  $("omni-parts").replaceChildren(...phase.parts.map((part) => {
    const span = document.createElement("span");
    span.textContent = part;
    return span;
  }));
  [...$("omni-stages").children].forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  selector.replaceChildren(...phase.code.map((key) => {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = sources?.[key]?.title ?? "Loading source…";
    return option;
  }));
  showSource();
  if (resetRgb) {
    const initial = phases[0];
    const reference = initial.motion?.[0] ?? frameSources?.[active.id]?.[0];
    showStagePerception(active.id === "fridge" ? initial.frame : undefined,
      reference, initial.title, workbench?.perception, workbench?.platform === "fanuc");
  }
}

function showPhase(index, resetRgb = false) {
  presentPhase(index, resetRgb);
  $("omni-stage-source").open = false;
  configureRun(phases, index, sources, repository, presentPhase, frameSources?.fridgeOpening, workbench);
}

function setWorkbenchStatus(message = "", pending = false) {
  const workbenchPanel = $("simulation-workbench");
  const content = $("workbench-content");
  const status = $("workbench-loading");
  workbenchPanel.toggleAttribute("data-loading", pending);
  content.inert = pending;
  content.setAttribute("aria-busy", String(pending));
  status.textContent = message;
  status.hidden = !message;
}

async function selectTask(task) {
  const request = ++selection;
  setWorkbenchStatus("Loading…", true);
  configureRun([], -1, sources, repository, presentPhase);
  active = task;
  for (const button of $("omni-picker").children) button.setAttribute("aria-pressed", button.dataset.id === task.id);
  const panel = $("simulation-workbench").querySelector(".omni-grid");
  const strip = $("omni-stages");
  try {
    if (task.id === "fridge") {
      workbench = undefined;
      const intervals = [[.40, 1.10], [1.10, 2.75], [2.75, 4.05], null];
      phases = task.phases.map((phase, index) => ({ ...phase, interval: intervals[index] }));
    } else {
      const data = await loadWorkbench(task, platform);
      if (request !== selection) return;
      workbench = prepareWorkbench(task, data, repository, sources);
      phases = workbench.stages;
    }
    $("omni-record-note").textContent = platform === "meta" ?
      "SAM proposals were regenerated on the recorded RGB. The browser uses registered MuJoCo point clouds and the released costs to solve an illustrative path within the captured workspace." :
      "Original OmniGibson RGB. Browser costs use reconstructed scene geometry; SAM candidates were regenerated offline. The camera footage is synchronized to the displayed path progress.";
    const provenance = platform === "meta" ? "Registered MuJoCo geometry and published programs" :
      "Reconstructed geometry and released GeoManip planner";
    const fanuc = workbench?.platform === "fanuc";
    $("fridge-path-note").firstChild.textContent = fanuc ?
      "FANUC scene follows the saved joint targets. Synchronized RGB shows the original PhysX water simulation. " : provenance + ". ";
    $("workbench-fetch-credit").hidden = fanuc;
    $("workbench-fanuc-credit").hidden = !fanuc;
    const runner = $("workbench-runner");
    runner.href = fanuc ? "assets/workbench/fanuc-pour/task.json" :
      `${releaseRepository}${platform === "meta" ? "metaworld_experiment" : "omnigibson_experiment"}`;
    runner.textContent = fanuc ? "FANUC plan and provenance" : "Released runner";
    if (fanuc) {
      $("omni-record-note").textContent = "FANUC LR Mate 200iD · Isaac Sim recording. Each stage re-solves the Cartesian path from the saved GeoManip subgoal. After pouring, the arm sets the cup back on the table and retracts. The matching PhysX run measured 543 water particles reaching the plate.";
    }
    $("fridge-optimizer-view").querySelector(".legend-joint").hidden = task.id !== "fridge";
    panel.hidden = strip.hidden = false;
    buildStageStrip();
    showPhase(0, true);
    const firstFrame = $("omni-rgb-frame");
    const firstScene = fanuc ? load3D().then(() => new Promise(requestAnimationFrame)) : undefined;
    await Promise.all([firstFrame.decode(), firstScene]);
    if (request === selection) setWorkbenchStatus();
  } catch (error) {
    if (request !== selection) return;
    configureRun([], -1, sources, repository, presentPhase);
    panel.hidden = strip.hidden = true;
    $("omni-rgb-frame").removeAttribute("src");
    setWorkbenchStatus(`Could not load ${task.title}. Select the task to retry.`);
  }
}

selector.addEventListener("change", showSource);

function mountPlatform() {
  const selected = location.hash === "#studio" ? "meta" : "omni";
  if (platform === selected) return;
  platform = selected;
  const current = selected === "meta" ? metaTasks : omniTasks;
  $("omni-picker").setAttribute("aria-label", selected === "meta" ? "Meta-World task" : "OmniGibson and FANUC tasks");
  $("omni-stages").setAttribute("aria-label", selected === "meta" ? "Meta-World stages" : "OmniGibson and FANUC stages");
  $("omni-open").hidden = selected === "omni";
  $("meta-open").hidden = selected === "meta";
  $(`${selected}-host`).append($("simulation-workbench"));
  $("omni-picker").replaceChildren(...current.map((task) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.id = task.id;
    button.textContent = task.title;
    button.addEventListener("click", () => {
      void selectTask(task);
      prepareSolver(platform);
    });
    return button;
  }));
  void selectTask(current[0]);
}

async function readAsset(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url}.`);
  return response.json();
}
const initialHost = location.hash === "#studio" ? "meta-host" : "omni-host";
$(initialHost).append($("simulation-workbench"));
try {
  [sources, frameSources] = await Promise.all([
    readAsset("assets/omni-source.json"),
    readAsset("assets/omni-frames/frames.json"),
  ]);
  if (!sources.parser || !Array.isArray(frameSources.fridge)) throw new Error("Incomplete demo manifest.");
  setSegmentationSource(sources.parser);
  mountPlatform();
  const prepareStudio = () => {
    if (["#studio", "#omnigibson"].includes(location.hash)) {
      mountPlatform();
      prepareSolver(platform);
    }
  };
  prepareStudio();
  window.addEventListener("hashchange", prepareStudio);
} catch (error) {
  $("simulation-workbench").querySelector(".omni-grid").hidden = true;
  setWorkbenchStatus(`The workbench could not initialize. ${error.message} Reload to retry.`);
}
