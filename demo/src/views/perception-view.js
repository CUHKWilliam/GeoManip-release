import { createRgbPlayer } from "./rgb-player.js?v=7";
import { repository } from "../app/task-catalog.js?v=2";
import { line, showPython } from "./code-view.js";

const $ = (id) => document.getElementById(id);
const viewer = $("omni-rgb-viewer");
const rgb = $("omni-rgb-frame");
const executionVideo = $("omni-execution-video");
const canvas = $("fridge-part-frame");
const rgbMedia = rgb.parentElement;
const sensorPreview = $("workbench-sensor-preview");
const sensorFrame = $("workbench-sensor-frame");
const controls = $("fridge-views");
const detail = $("fridge-mask-detail");
const sourceLink = $("fridge-mask-source");
const legend = $("fridge-mask-legend");
const candidatePanel = $("fridge-candidates");
const candidatePicker = $("fridge-candidate-picker");
const candidateImage = $("fridge-candidate-image");
const proposals = $("fridge-run-proposals");
const samAssets = "assets/fridge/sam";
const context = canvas.getContext("2d");
const colors = { crop: "#d6bbff", door: "#42d4f6", handle: "#c7fb6f", hinge: "#f7ae73" };
const layers = new Map();
let keyframes;
let stageKey;
let reference;
let executionTime;
let title;
let view = "rgb";
let focus;
let revision = 0;
let liveHinge;
let candidates;
let candidateData;
let workbenchVision;
let fanucRecording = false;

function loadKeyframes() {
  keyframes ??= fetch("assets/fridge/keyframes.json").then((response) => {
    if (!response.ok) throw new Error("Segmentation data could not load.");
    return response.json();
  }).catch((error) => {
    keyframes = undefined;
    throw error;
  });
  return keyframes;
}

function loadLayer(key, part) {
  const url = key === "selected" ? `${samAssets}/selected-${part}.png` : `assets/fridge/${key}-${part}.png`;
  if (!layers.has(url)) {
    const image = new Image();
    layers.set(url, new Promise((resolve, reject) => {
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("A segmentation layer could not load."));
      image.src = url;
    }).catch((error) => {
      layers.delete(url);
      throw error;
    }));
  }
  return layers.get(url);
}

function loadCandidates() {
  candidates ??= fetch(`${samAssets}/candidates.json`).then((response) => {
    if (!response.ok) throw new Error("SAM candidates could not load.");
    return response.json();
  }).catch((error) => {
    candidates = undefined;
    throw error;
  });
  return candidates;
}

export function setSegmentationSource(parser) {
  if (!parser) return;
  const first = parser.blocks.find(({ title }) => title === "Propose and filter SAM masks");
  const last = parser.blocks.at(-1);
  const excerpt = parser.source.split("\n").slice(first.first - 1, last.last);
  showPython($("fridge-candidate-code"), excerpt.join("\n"));
  $("fridge-candidate-source").hidden = false;
}

function showCandidate() {
  const index = Number(candidatePicker.value);
  const { selected, selectedHandle } = candidateData;
  candidateImage.src = `${samAssets}/candidate-${index}.webp`;
  candidateImage.alt = `SAM candidate image ${index}, red overlay on the left and binary mask on the right.`;
  $("fridge-candidate-note").textContent = index === selected
    ? `Image ${selected} matches the door best. This demo chooses it by overlap with the annotated door, following the released prompt’s door-edge example.`
    : index === selectedHandle ? `Image ${index} matches the handle. It is selected separately from the door.`
      : `Inspecting image ${index}. Image ${selected} is the door mask used to recover the hinge.`;
}

function showCandidates(data) {
  if (!candidateData) {
    candidateData = data;
    candidatePicker.replaceChildren(...data.candidates.map(({ index }) =>
      new Option(`Image ${index}${index === data.selected ? " · chosen door" : index === data.selectedHandle ? " · chosen handle" : ""}`, index)));
    candidatePicker.value = data.selected;
    [candidateImage.width, candidateImage.height] = [data.cropSize[0] * 2, data.cropSize[1]];
    showCandidate();
  }
  $("fridge-candidate-pair").hidden = false;
  candidatePanel.hidden = false;
}

function showReference(asset, time, description) {
  rgb.hidden = !asset;
  if (asset && rgb.getAttribute("src") !== `assets/${asset}`) rgb.src = `assets/${asset}`;
  rgb.alt = description;
  $("omni-frame-time").textContent = Number.isFinite(time) ? `${time.toFixed(2)} s` : "";
}

function showLegend(entries) {
  legend.replaceChildren(...entries.map(([label, color]) => {
    const span = document.createElement("span");
    span.style.color = color;
    span.textContent = label;
    return span;
  }));
}

function showDescription(label, description, linkText, path) {
  $("omni-frame-label").textContent = label;
  detail.textContent = description;
  sourceLink.hidden = !path;
  if (path) {
    sourceLink.href = repository + path;
    sourceLink.textContent = linkText;
  }
}

export function showStagePerception(key, stageReference, stageTitle, vision, recordedInIsaac = false) {
  fanucRecording = recordedInIsaac;
  viewer.toggleAttribute("data-fanuc", fanucRecording);
  if (workbenchVision !== vision) candidateData = undefined;
  workbenchVision = vision;
  stageKey = key;
  reference = stageReference;
  title = stageTitle;
  view = "rgb";
  focus = undefined;
  viewer.toggleAttribute("data-fridge", Boolean(key || vision));
  controls.hidden = !key && !vision;
  for (const mode of ["crop", "hinge"]) controls.querySelector(`[data-view="${mode}"]`).hidden = Boolean(vision);
  controls.querySelector('[data-view="candidates"]').textContent = vision?.platform === "meta" ? "SAM + instances" : "SAM + prompt";
  $("fridge-candidate-label").textContent = "Mask candidate";
  executionTime = undefined;
  render();
}

export function setPlaybackActive(active) {
  viewer.toggleAttribute("data-running", active);
  controls.inert = active;
  if (!active && closeWorkbenchSensor()) view = "rgb";
  if (!active && !proposals.hidden) {
    view = "rgb";
    render();
  }
}

export function showFridgeExecutionFrame(frame) {
  view = "rgb";
  ++revision;
  showOverlayMode();
  showReference(frame.asset, frame.time, "Original OmniGibson opening reference during path execution");
  showDescription("RGB reference · executing path", "");
}

const rgbPlayer = createRgbPlayer(executionVideo, {
  onStart() {
    view = "rgb";
    ++revision;
    showOverlayMode(true);
    if (fanucRecording) showDescription("Isaac Sim recording", "");
    else showDescription("Recorded reference RGB", "Synchronized with the live 3D execution.");
  },
  onTime(time) {
    executionTime = time;
    const caption = `${time.toFixed(2)} s`;
    if ($("omni-frame-time").textContent !== caption) $("omni-frame-time").textContent = caption;
  },
  onFinish(stopped) {
    const label = fanucRecording ? "Isaac Sim recording" : "Recorded reference RGB";
    showDescription(`${label} · ${stopped ? "paused" : "stage complete"}`, "");
  },
});

export const preloadExecutionVideo = rgbPlayer.preload;
export const followExecutionVideo = rgbPlayer.play;

export function restoreExecutionRGB() {
  view = "rgb";
  if (closeWorkbenchSensor()) return;
  if (executionTime === undefined) {
    render();
    return;
  }
  ++revision;
  showOverlayMode(true);
  executionVideo.hidden = false;
  $("omni-frame-time").textContent = `${executionTime.toFixed(2)} s`;
  showDescription("Recorded reference RGB · paused", "");
}

export async function showExecutedBoundary(frame, signal, keepVideo = false) {
  if (!frame) return;
  reference = frame;
  if (keepVideo && !executionVideo.hidden) return;
  const request = ++revision;
  showReference(frame.asset, frame.time, "Recorded RGB at the completed stage");
  try {
    await rgb.decode();
  } catch {
    return;
  }
  if (signal?.aborted || request !== revision) return;
  executionTime = undefined;
  showOverlayMode();
  showDescription("Recorded reference RGB · stage complete", "");
}

export function focusFridgeParts(part, layer = part === "hinge" ? "hinge" : "masks") {
  if (!stageKey || (view === layer && focus === part)) return;
  view = layer;
  focus = part;
  return render();
}

export async function hingeSegmentationInput(source) {
  liveHinge = undefined;
  const [{ closed }, data] = await Promise.all([loadKeyframes(), loadCandidates()]);
  const [width, height] = closed.size;
  return { type: "mask", source, width, height, runs: data.hingeDoorRuns, trace: true };
}

export async function drawHingeResult(result, signal, animate) {
  const { closed } = await loadKeyframes();
  signal.throwIfAborted();
  const [width, height] = closed.size;
  const layer = document.createElement("canvas");
  layer.width = width;
  layer.height = height;
  const drawing = layer.getContext("2d");
  drawing.fillStyle = colors.hinge;
  for (const [start, length] of result.runs) {
    for (let i = start; i < start + length; i++) drawing.fillRect(i % width - 1, Math.floor(i / width), 3, 1);
  }
  liveHinge = { layer, pixels: result.pixels };
  await revealFridgeMask("hinge", signal, animate);
}

export async function compareFridgeProposals(part, signal, animate, compare) {
  const data = await loadCandidates();
  signal.throwIfAborted();
  const key = part === "door" ? "doorIoU" : "handleIoU";
  const target = part === "door" ? "door panel" : "handle";
  const records = data.candidates.map(({ index, [key]: score }) => ({
    id: index, score, thumbnail: `fridge/sam/candidate-thumb-${index}.webp`,
  }));
  return rankProposals(records, target, part === "door" ? data.selected : data.selectedHandle, signal, animate, compare);
}

export async function rankProposals(records, target, expected, signal, animate, compare) {
  const tiles = records.map(({ id: index, thumbnail, image: path }) => {
    const tile = document.createElement("li");
    tile.dataset.proposal = index;
    const image = new Image();
    image.src = `assets/${thumbnail ?? path.replace(/\.webp$/, "-thumb.webp")}`;
    image.alt = `SAM proposal ${index}, RGB overlay and binary mask`;
    const score = document.createElement("span");
    score.textContent = `#${index}`;
    tile.append(image, score);
    return { tile, image, score };
  });
  await Promise.all(tiles.map(({ image }) => image.decode()));
  signal.throwIfAborted();
  ++revision;
  view = "candidates";
  showOverlayMode();
  proposals.replaceChildren(...tiles.map(({ tile }) => tile));
  proposals.hidden = false;
  showMaskDescription(`${records.length} SAM proposals · ${target}`);
  await animate(200, signal, () => {});
  compare();

  let scanned = 0;
  let best;
  function inspect(index) {
    const record = records[index];
    tiles[index - 1]?.tile.removeAttribute("data-checking");
    tiles[index].tile.dataset.checking = "";
    tiles[index].score.textContent = `#${record.id} · ${Math.round(record.score * 100)}%`;
    if (!best || record.score > best.score) {
      best = record;
      tiles.forEach(({ tile }, i) => tile.toggleAttribute("data-winner", i === index));
    }
  }
  const interval = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 120;
  await animate(interval * tiles.length, signal, (elapsed) => {
    const count = interval ? Math.min(tiles.length, 1 + Math.floor(elapsed / interval)) : tiles.length;
    while (scanned < count) inspect(scanned++);
  });
  tiles.at(-1).tile.removeAttribute("data-checking");
  if (best.id !== expected) throw new Error(`The ranked ${target} mask differs from the stored choice.`);
  showMaskDescription(`Selected #${best.id} · ${target} · ${(best.score * 100).toFixed(1)}% IoU`);
  await animate(200, signal, () => {});
}

export async function revealFridgeMask(part, signal, animate) {
  const [{ closed }, data, layer, door] = await Promise.all([
    loadKeyframes(), loadCandidates(),
    part === "hinge" && liveHinge ? liveHinge.layer : loadLayer("selected", part),
    part === "handle" || part === "hinge" ? loadLayer("selected", "door") : null,
  ]);
  signal.throwIfAborted();
  ++revision;
  view = part === "hinge" ? "hinge" : "masks";
  focus = part;
  showOverlayMode();
  showReference(closed.source, closed.time, "Closed-door RGB");
  await rgb.decode();
  signal.throwIfAborted();

  const layersByPart = {
    door: [`Door panel · image ${data.selected}`, colors.door, "Selected by overlap with the annotated door."],
    handle: [`Handle · image ${data.selectedHandle}`, colors.handle, "Selected separately by overlap with the annotated handle."],
    hinge: [`Hinge edge · ${liveHinge?.pixels ?? data.hingePixels} px`, colors.hinge, "The Python output keeps the rightmost foreground pixel in each visible row."],
  };
  const [label, color, explanation] = layersByPart[part];
  showLegend([[label, color]]);
  showDescription("RGB + " + label,
    part === "hinge" ? explanation : `${explanation} Masks from the recorded SAM rerun.`,
    part === "hinge" ? "Fridge hinge prompt" : "Released mask selection",
    part === "hinge" ? "segm_prompts/prompt0/prompt.txt" : "geometry_parser.py#L124-L210");
  canvas.hidden = false;
  const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 720;
  await animate(duration, signal, (elapsed) => {
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (door) {
      context.globalAlpha = .38;
      context.drawImage(door, 0, 0);
      context.globalAlpha = 1;
    }
    const height = duration ? Math.min(1, elapsed / duration) * canvas.height : canvas.height;
    if (height > 0) context.drawImage(layer, 0, 0, canvas.width, height, 0, 0, canvas.width, height);
  });
}

function drawCrop(box) {
  const [left, top, right, bottom] = box;
  context.fillStyle = "rgba(7, 15, 24, .6)";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.clearRect(left, top, right - left, bottom - top);
  context.strokeStyle = colors.crop;
  context.lineWidth = 3;
  context.setLineDash([9, 5]);
  context.strokeRect(left, top, right - left, bottom - top);
  context.setLineDash([]);
}

function showOverlayMode(keepVideo = false) {
  canvas.hidden = true;
  proposals.hidden = true;
  if (!sensorPreview.hidden) return;
  if (!keepVideo) rgbPlayer.hide();
  candidatePanel.hidden = true;
  rgb.parentElement.hidden = false;
  viewer.dataset.overlay = view;
  for (const button of controls.children) button.setAttribute("aria-pressed", button.dataset.view === view);
  $("fridge-parts").hidden = view === "rgb";
}

function loadOverlay(asset) {
  const url = `assets/${asset}`;
  if (!layers.has(url)) {
    const image = new Image();
    image.src = url;
    layers.set(url, image.decode().then(() => image).catch((error) => {
      layers.delete(url);
      throw error;
    }));
  }
  return layers.get(url);
}

export async function revealWorkbenchMask(part, signal, animate) {
  const image = await loadOverlay(part.overlay);
  signal.throwIfAborted();
  ++revision;
  view = "masks";
  showOverlayMode();
  const base = sensorPreview.hidden ? rgb : sensorFrame;
  if (base === rgb) showReference(workbenchVision.asset, workbenchVision.time, "Recorded RGB for segmentation");
  await base.decode();
  signal.throwIfAborted();
  showMaskDescription(`RGB + ${part.label}${part.manual ? " · annotated" : ""}`);
  canvas.hidden = false;
  const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 600;
  await animate(duration, signal, (elapsed) => {
    context.clearRect(0, 0, 480, 480);
    const height = duration ? Math.min(1, elapsed / duration) * 480 : 480;
    if (height > 0) context.drawImage(image, 0, 0, 480, height, 0, 0, 480, height);
  });
}

function showMaskDescription(label) {
  if (sensorPreview.hidden) {
    showDescription(label, "");
  } else {
    $("workbench-sensor-label").textContent = `Segmentation reference · ${workbenchVision.time.toFixed(2)} s · ${label}`;
  }
}

function closeWorkbenchSensor() {
  if (sensorPreview.hidden) return false;
  sensorPreview.hidden = canvas.hidden = proposals.hidden = true;
  rgbMedia.append(canvas, proposals);
  return true;
}

export function showWorkbenchSensor() {
  ++revision;
  view = "rgb";
  showOverlayMode();
  if (Number.isFinite(workbenchVision.time) && workbenchVision.time !== reference?.time) {
    sensorFrame.src = `assets/${workbenchVision.asset}`;
    sensorFrame.parentElement.append(canvas, proposals);
    sensorPreview.hidden = false;
    showMaskDescription("Recorded RGB");
    return;
  }
  showReference(workbenchVision.asset, workbenchVision.time, "Recorded RGB for segmentation");
  showDescription(workbenchVision.platform === "meta" ? "MuJoCo RGB-D capture" : "Original RGB · segmentation reference", "");
}

async function renderWorkbench(request) {
  showReference(workbenchVision.asset, workbenchVision.time, "Recorded RGB for segmentation");
  if (view === "candidates") {
    const records = workbenchVision.parts.flatMap((part) =>
      [...(part.image ? [{ image: part.image }] : []), ...(part.candidates ?? [])]
        .map((entry) => ({ ...entry, label: part.label })));
    candidatePicker.replaceChildren(...records.map((entry, index) => new Option(
      entry.id === undefined ? `${entry.label} · MuJoCo instance` :
        `${entry.label} · SAM #${entry.id} · ${Math.round(entry.score * 100)}%`, index)));
    function showPair() {
      const entry = records[Number(candidatePicker.value)];
      candidateImage.src = `assets/${entry.image}`;
      candidateImage.alt = `${entry.label} RGB overlay and binary mask`;
      $("fridge-candidate-note").textContent = entry.id === undefined ?
        "Captured MuJoCo instance mask and RGB. The released part program refines the selected instance." :
        "SAM ViT-B rerun with part-box prompts. The demo compares these candidates with an annotated reference.";
    }
    candidatePicker.onchange = showPair;
    showPair();
    $("fridge-candidate-pair").hidden = false;
    candidatePanel.hidden = false;
    rgb.parentElement.hidden = true;
    showDescription(workbenchVision.platform === "meta" ? "SAM proposals and MuJoCo instances" : "SAM proposals", "");
  } else {
    const images = await Promise.all(workbenchVision.parts.map(({ overlay }) => loadOverlay(overlay)));
    if (request !== revision) return;
    context.clearRect(0, 0, 480, 480);
    for (const image of images) context.drawImage(image, 0, 0);
    canvas.hidden = false;
    showDescription("RGB + selected parts", workbenchVision.parts.map(({ label }) => label).join(" · "));
  }
}

async function render() {
  const request = ++revision;
  showOverlayMode();
  candidatePicker.onchange = workbenchVision ? null : showCandidate;
  candidatePanel.querySelector(".candidate-prompts").hidden = Boolean(workbenchVision);
  if (view === "rgb") {
    const simulator = fanucRecording ? "Isaac Sim" : workbenchVision?.platform === "meta" ? "MuJoCo" : "OmniGibson";
    showReference(reference?.asset, reference?.time, `Recorded ${simulator} frame · ${title}`);
    showDescription(fanucRecording ? "Isaac Sim recording" : "Original RGB", "");
    return;
  }

  const mode = view;
  const frameKey = mode === "hinge" ? "closed" : stageKey;
  const part = focus;
  showLegend([]);
  showDescription("Original RGB", "Loading overlay…");
  try {
    if (workbenchVision) {
      await renderWorkbench(request);
      return;
    }
    if (mode === "candidates") {
      const data = await loadCandidates();
      if (request !== revision) return;
      showCandidates(data);
      rgb.parentElement.hidden = true;
      $("omni-frame-time").textContent = "0.40 s · closed door";
      showDescription(`SAM ${data.model} · ${data.count} proposals`,
        `SAM was rerun on a reconstructed crop from the published RGB.${data.model === "ViT-B" ? " This rerun uses ViT-B with a 0.90 mask stability threshold. The released parser uses ViT-H." : ""} The released fridge example shows the VLM selecting image 2, right edge, in its own three-pair prompt.`,
        "Released fridge prompt and example answer", "segm_prompts/prompt0/prompt.txt");
      return;
    }
    const frame = (await loadKeyframes())[frameKey];
    if (request !== revision) return;
    const data = mode === "hinge" ? await loadCandidates() : undefined;
    if (request !== revision) return;
    const names = mode === "hinge" ? ["door", "hinge"] : mode === "masks" ? ["door", "handle"] : [];
    const images = await Promise.all(names.map((name) =>
      name === "hinge" && liveHinge ? liveHinge.layer : loadLayer(data ? "selected" : frameKey, name)));
    if (request !== revision) return;

    showReference(frame.source, frame.time, mode === "hinge" ? "Closed-door RGB for hinge extraction" : `Original OmniGibson frame · ${title}`);
    context.clearRect(0, 0, canvas.width, canvas.height);
    for (const [index, name] of names.entries()) {
      context.globalAlpha = mode === "hinge" && name === "door" ? .38 : part && name !== part ? .23 : 1;
      context.drawImage(images[index], 0, 0);
    }
    context.globalAlpha = 1;
    if (mode === "crop") {
      drawCrop(frame.objectBox);
      showLegend([["Fridge crop", colors.crop]]);
      showDescription("RGB + object crop",
        "Grounding DINO locates the named object. GeoManip pads the box and gives the crop to SAM. This box is reconstructed from the published RGB.",
        "Grounding and crop code", "geometry_parser.py#L97-L124");
    } else if (mode === "masks") {
      if (part === "handle") line(context, ...frame.axis, colors.handle, 3);
      showLegend([["Door panel", colors.door], ["Handle", colors.handle]]);
      showDescription("RGB + part masks",
        "SAM proposes masks inside the crop. GeoManip uses the requested part description to select or refine a mask, then lifts it with depth. These visible parts are reconstructed from the published RGB.",
        "Mask selection and refinement", "geometry_parser.py#L235-L253");
    } else {
      const pixels = liveHinge?.pixels ?? data.hingePixels;
      showLegend([["Door mask", colors.door], [`Hinge edge · ${pixels} px`, colors.hinge]]);
      showDescription("Closed-door RGB + hinge axis",
        `The released edge function ${liveHinge ? "just extracted" : "extracts"} the orange hinge pixels from SAM image ${data.selected}. We exclude rows where the gripper covers the seam. GeoManip lifts the mask with depth and fits the 3D rotation axis.`,
        "Fridge hinge prompt", "segm_prompts/prompt0/prompt.txt");
    }
    canvas.hidden = false;
  } catch (error) {
    if (request !== revision) return;
    showReference(reference?.asset, reference?.time, `Original OmniGibson frame · ${title}`);
    showDescription("Original RGB", error.message);
  }
}

for (const button of controls.children) button.addEventListener("click", () => {
  view = button.dataset.view;
  focus = undefined;
  render();
});
$("fridge-selected-hinge").addEventListener("click", () => focusFridgeParts("hinge"));

// Illustrative fixture, centered on the rail. x is the door normal and z is up.
const door = Array.from({ length: 9 }, (_, i) => Array.from({ length: 7 }, (_, j) =>
  [0, -0.44 + i * 0.06, -0.36 + j * 0.12])).flat();
const handle = Array.from({ length: 9 }, (_, i) => [0.07, 0, -0.19 + i * 0.0475]);
const poses = [
  { z: 0.12, yaw: 36, roll: 40 }, { z: -0.12, yaw: -23, roll: 25 },
  { z: 0.05, yaw: 12, roll: 90 }, { z: -0.07, yaw: -44, roll: 10 },
  { z: 0.08, yaw: 26, roll: -5 }, { z: -0.04, yaw: 0, roll: -28 },
  { z: 0.00, yaw: 0, roll: 0 }, { z: 0.12, yaw: -10, roll: 14 },
  { z: -0.12, yaw: 51, roll: 46 },
].map(({z, yaw, roll}) => {
  const a = yaw * Math.PI / 180;
  const b = roll * Math.PI / 180;
  return { center: [0.07, 0, z], approach: [-Math.cos(a), -Math.sin(a), 0],
           binormal: [-Math.sin(a) * Math.cos(b), Math.cos(a) * Math.cos(b), Math.sin(b)] };
});

export function graspCostInput(source) {
  return { type: "fridge-grasp", source, door, handle, candidates: poses, trace: true };
}
