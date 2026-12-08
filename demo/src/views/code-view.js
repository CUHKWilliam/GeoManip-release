export function bindStageCode(source, stage) {
  return source.replaceAll("stage_?_", `stage_${stage}_`);
}

export function showPython(element, source) {
  const tokens = /("""[\s\S]*?"""|"[^"\n]*"|'[^'\n]*'|#[^\n]*|\b(?:def|return|if|else|for|import|None|True|False)\b)/g;
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  for (const match of source.matchAll(tokens)) {
    fragment.append(source.slice(cursor, match.index));
    const span = document.createElement("span");
    const first = match[0][0];
    span.className = first === "#" ? "py-comment" : first === '"' || first === "'" ? "py-string" : "py-word";
    span.textContent = match[0];
    fragment.append(span);
    cursor = match.index + match[0].length;
  }
  fragment.append(source.slice(cursor));
  element.replaceChildren(fragment);
}

export function plotSurface(canvas) {
  const context = canvas.getContext("2d");
  const { width, height } = canvas;
  context.fillStyle = "#101923";
  context.fillRect(0, 0, width, height);
  return { context, width, height };
}

export function projection(center, width, height, unit) {
  return (point) => {
    const [x, y, z] = point.map((v, i) => v - center[i]);
    return [width * .5 + (x * .84 - y * .54) * unit,
            height * .52 + (x * .27 + y * .42 - z * .87) * unit];
  };
}

export function dot(context, point, radius, color, outline = false) {
  context.beginPath();
  context.arc(...point, radius, 0, 2 * Math.PI);
  if (outline) {
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();
  } else {
    context.fillStyle = color;
    context.fill();
  }
}

export function line(context, a, b, color, width = 1) {
  context.beginPath();
  context.moveTo(...a);
  context.lineTo(...b);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.stroke();
}

export function label(context, text, x, y, color = "#a6b7bf") {
  context.font = "14px ui-monospace, monospace";
  context.fillStyle = color;
  context.fillText(text, x, y);
}

const sampleColor = "#62def0";
const bestColor = "#c8fa74";
const startColor = "#f7aa6c";

export function drawSearch(canvas, stage, index, revealed) {
  const { context, width, height } = plotSurface(canvas);
  const candidate = stage.evaluations[index][1].slice(0, 3);
  const origin = stage.current;
  const choice = stage.choice;
  const midpoint = origin.map((v, i) => (v + choice[i]) * .5);
  const project = projection(midpoint, width, height, 275);
  const onScreen = ([x, y]) => x > 16 && x < width - 16 && y > 27 && y < height - 24;
  for (let i = -5; i <= 5; i++) {
    const a = i * .1;
    line(context, project([midpoint[0] + a, midpoint[1] - .49, 0]), project([midpoint[0] + a, midpoint[1] + .49, 0]), "#253743");
    line(context, project([midpoint[0] - .49, midpoint[1] + a, 0]), project([midpoint[0] + .49, midpoint[1] + a, 0]), "#253743");
  }
  for (const [name, cloud] of Object.entries(stage.snapshots.latest)) {
    const moving = stage.moving.includes(name);
    for (const point of cloud) {
      const position = moving ? point.map((v, i) => v + candidate[i] - origin[i]) : point;
      const projected = project(position);
      if (onScreen(projected)) dot(context, projected, 2.2, moving ? "#71d8f9" : "#beb1def0");
    }
  }
  const stride = Math.max(1, Math.floor((revealed + 1) / 150));
  for (let i = 0; i < revealed; i += stride) {
    const projected = project(stage.evaluations[i][1].slice(0, 3));
    if (onScreen(projected)) dot(context, projected, 2.3, "#62def04c");
  }
  const from = project(origin);
  const to = project(choice);
  line(context, from, to, "#c8fa7477", 1.4);
  dot(context, from, 5.5, startColor, true);
  dot(context, to, 7, bestColor, true);
  const projected = project(candidate);
  if (onScreen(projected)) dot(context, projected, 5.5, sampleColor);
  else label(context, "Current candidate is outside the view", 18, height - 15, sampleColor);
  label(context, "World-space candidate positions", 16, 22);
  if (choice[2] < 0) label(context, "Chosen target below table plane", 16, 44, "#f7aa6c");
}

export function drawObjective(canvas, stage, index, revealed) {
  const { context, width, height } = plotSurface(canvas);
  const rows = stage.evaluations;
  const left = 75;
  const right = width - 21;
  const top = 35;
  const bottom = height - 42;
  const maxCost = stage.chartMax;
  const minCost = stage.chartMin;
  const log = Math.log1p;
  const x = (i) => left + i * (right - left) / Math.max(1, rows.length - 1);
  const y = (cost) => bottom - (Math.max(log(minCost), Math.min(log(maxCost), log(Math.max(0, cost)))) - log(minCost)) *
    (bottom - top) / Math.max(.0001, log(maxCost) - log(minCost));
  for (let tick = 0; tick <= 4; tick++) {
    const tickY = bottom - (bottom - top) * tick / 4;
    line(context, [left, tickY], [right, tickY], "#2b3940");
    const cost = Math.expm1(log(minCost) + (log(maxCost) - log(minCost)) * tick / 4);
    label(context, cost.toPrecision(3), 9, tickY + 4);
  }
  for (let i = 0; i <= revealed; i += Math.max(1, Math.floor(rows.length / 500))) {
    dot(context, [x(i), y(rows[i][4])], 2.25, "#62def077");
  }
  context.beginPath();
  context.strokeStyle = bestColor;
  context.lineWidth = 2.6;
  for (let i = 0; i <= revealed; i++) {
    if (i === 0) context.moveTo(x(i), y(stage.runningMin[i]));
    else context.lineTo(x(i), y(stage.runningMin[i]));
  }
  context.stroke();
  const point = [x(index), y(rows[index][4])];
  line(context, [point[0], top], [point[0], bottom], "#62def065");
  dot(context, point, 4.7, sampleColor);
  label(context, "Objective · log scale", left, 23);
  label(context, "1", left, height - 13);
  label(context, rows.length.toLocaleString(), right - 44, height - 13);
}
