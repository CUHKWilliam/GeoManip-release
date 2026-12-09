import assert from "node:assert/strict";
import { readdir, readFile, stat } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import path from "node:path";

async function filesIn(dir) {
  const items = await readdir(dir, { withFileTypes: true, recursive: true });
  return items.filter(item => item.isFile()).map(item => path.join(item.parentPath ?? item.path, item.name));
}

for (const file of (await filesIn("src")).filter(file => file.endsWith(".js"))) {
  const check = spawnSync(process.execPath, ["--check", file], { stdio: "inherit" });
  assert.equal(check.status, 0, `Invalid JavaScript in ${file}`);
}

const assets = "public/assets";
async function asset(name) {
  const file = name?.split("?", 1)[0];
  assert(file && !path.isAbsolute(file) && !file.split("/").includes(".."), `Invalid asset path: ${name}`);
  assert((await stat(path.join(assets, file))).isFile(), `Missing asset: ${file}`);
}
const data = async (name) => JSON.parse(await readFile(path.join(assets, name), "utf8"));

async function validateFrames(frames) {
  let previousTime = -Infinity;
  for (const frame of frames) {
    assert(Number.isFinite(frame.time) && frame.time >= previousTime, "RGB frames must be ordered.");
    previousTime = frame.time;
    await asset(frame.asset);
  }
}

async function validateParts(parts) {
  for (const part of parts) {
    await asset(part.overlay);
    if (part.rawOverlay) await asset(part.rawOverlay);
    if (part.samOverlay) await asset(part.samOverlay);
    if (part.image) await asset(part.image);
    const proposals = part.candidates;
    assert(proposals?.length, `No proposals for ${part.label}`);
    assert.equal(new Set(proposals.map(item => item.id)).size, proposals.length);
    for (const { image, score } of proposals) {
      assert(score >= 0 && score <= 1, `Invalid mask score for ${part.label}`);
      await asset(image);
      await asset(image.replace(/\.webp$/, "-thumb.webp"));
    }
    const winner = proposals.find(candidate => candidate.id === part.selected);
    assert(winner && winner.score === Math.max(...proposals.map(({ score }) => score)), `Incorrect mask selected for ${part.label}`);
  }
}

for (const frames of Object.values(await data("omni-frames/frames.json"))) await validateFrames(frames);
const scenes = [
  ["pen", "vision", 4], ["typing", "vision", 4], ["fanuc-pour", "task", 9],
  ["shelf-place", "task", 3], ["button-top", "task", 4], ["button-side", "task", 4], ["handle-press", "task", 3],
];
for (const [id, kind, count] of scenes) {
  const scene = await data(`workbench/${id}/${kind}.json`);
  if (scene.perception) {
    await asset(scene.perception.asset);
    await validateParts(scene.perception.parts);
  }
  const stages = scene.motion ?? scene.stages.map(({ motion }) => motion);
  assert.equal(stages.length, count, `Stage count for ${id}`);
  for (const stage of stages) await validateFrames(stage);
  await asset(scene.video ?? (kind === "vision" ? `workbench/${id}/motion.mp4` : `${id}.mp4`));
}
const sources = await data("omni-source.json");
for (const [key, entry] of Object.entries(sources)) {
  const length = entry.source.split("\n").length;
  for (const block of entry.blocks ?? []) {
    assert(block.first > 0 && block.last >= block.first && block.last <= length, `Bad source block for ${key}`);
  }
}
const fridge = await data("fridge/sam/candidates.json");
for (const { index } of fridge.candidates) {
  await asset(`fridge/sam/candidate-${index}.webp`);
  await asset(`fridge/sam/candidate-thumb-${index}.webp`);
}
await asset("fridge/motion.mp4");
console.log("JavaScript syntax and referenced workbench data verified for all eight tasks.");
