import { expect, test } from "@playwright/test";

const cases = [
  ["#omnigibson", "fridge", 4], ["#omnigibson", "pen", 4], ["#omnigibson", "typing", 4],
  ["#studio", "fanuc-pour", 9],
];

async function select(page, route, task) {
  await page.goto(route || "#omnigibson");
  await page.locator(`#omni-picker button[data-id="${task}"]`).click();
  await expect(page.locator(".omni-run-actions button")).toHaveCount(1);
  await expect(page.locator("#fridge-trace-play")).toHaveText("Run all stages");
  await expect(page.locator("#fridge-trace-play")).toBeEnabled();
}

async function expectStudioInViewport(page) {
  const panels = await page.evaluate(() => {
    const selectors = ["#omni-picker", "#omni-stages", "#omni-run-bar", "#omni-rgb-viewer",
      "#fridge-optimizer-view", "#stage-cost-functions", "#fridge-trace-steps"];
    return Object.fromEntries(selectors.map(selector => {
      const box = document.querySelector(selector).getBoundingClientRect();
      return [selector, box.width > 0 && box.height > 0 && box.top >= -1 && box.bottom <= innerHeight + 1];
    }));
  });
  for (const [selector, visible] of Object.entries(panels)) expect(visible, selector).toBe(true);
}


async function watchExecution(page) {
  await page.evaluate(() => {
    const video = document.getElementById("omni-execution-video");
    window.workbenchEvidence = { proposals: false, unexpected: [], wrongOverlay: [], stages: [], steps: [],
      timestamps: {}, geometryAtStart: {}, rgbAfter3D: false, penGripAngles: [], keyStates: {},
      runStages: [], runActivities: [], costsDuringSolve: {}, penFramesBeforePlayback: [], penRewinds: [], sawSeparateSensor: false };
    const rgbPanel = document.getElementById("omni-rgb-viewer");
    const optimizer = document.getElementById("fridge-optimizer-view");
    const geometryState = document.getElementById("fridge-geometry-state");
    const runStage = document.getElementById("omni-run-stage");
    const runActivity = document.getElementById("omni-run-activity");
    new MutationObserver(() => {
      if (["Solving waypoints…", "Solving FANUC TCP waypoints…"].includes(runActivity.textContent)) {
        const phase = document.getElementById("omni-stage-time").textContent;
        const panel = document.getElementById("stage-cost-functions");
        if (!panel.hidden) window.workbenchEvidence.costsDuringSolve[phase] =
          document.getElementById("stage-cost-code").textContent;
      }
    }).observe(runActivity, { childList: true });
    for (const [node, values] of [[runStage, window.workbenchEvidence.runStages],
      [runActivity, window.workbenchEvidence.runActivities]]) {
      new MutationObserver(() => {
        if (node.textContent && !values.includes(node.textContent)) values.push(node.textContent);
      }).observe(node, { childList: true });
    }
    new MutationObserver(() => {
      const stage = document.getElementById("omni-stage-time").textContent;
      const geometry = geometryState.textContent;
      if (!stage || !geometry.startsWith("Gripper closed")) return;
      const states = window.workbenchEvidence.keyStates[stage] ??= [];
      if (states.at(-1) !== geometry) states.push(geometry);
    }).observe(geometryState, { childList: true });
    const rgb = document.getElementById("omni-rgb-frame");
    const sensorPreview = document.getElementById("workbench-sensor-preview");
    let penPlaybackStarted = false;
    let lastPenTime = 0;
    function sample() {
      const evidence = window.workbenchEvidence;
      const proposalView = document.getElementById("fridge-run-proposals");
      if (!rgbPanel.hidden && !optimizer.hidden) {
        const rgbPosition = rgbPanel.getBoundingClientRect();
        const optimizerPosition = optimizer.getBoundingClientRect();
        evidence.rgbAfter3D ||= rgbPosition.top > optimizerPosition.top + 1 ||
          (Math.abs(rgbPosition.top - optimizerPosition.top) <= 1 && rgbPosition.left > optimizerPosition.left + 1);
      }
      const penGrip = geometryState.textContent.match(/jaw motion to pen axis: (\d+\.\d+)°/);
      if (penGrip && !evidence.penGripAngles.includes(penGrip[1])) evidence.penGripAngles.push(penGrip[1]);
      evidence.proposals ||= !proposalView.hidden && proposalView.childElementCount === 9;
      const stage = document.getElementById("omni-stage-time").textContent;
      if (stage && stage !== evidence.stages.at(-1)) evidence.stages.push(stage);
      const step = document.querySelector("#fridge-trace-steps [aria-current]")?.textContent;
      if (document.querySelector('#omni-picker [data-id="pen"][aria-pressed="true"]') &&
          document.getElementById("omni-run-bar").hasAttribute("data-running")) {
        evidence.sawSeparateSensor ||= !sensorPreview.hidden && sensorPreview.contains(proposalView);
        if (!video.hidden && video.readyState >= 2) {
          penPlaybackStarted = true;
          if (video.currentTime < lastPenTime) evidence.penRewinds.push([lastPenTime, video.currentTime]);
          lastPenTime = video.currentTime;
        } else if (!penPlaybackStarted && !rgb.hidden) {
          const asset = rgb.getAttribute("src");
          if (!evidence.penFramesBeforePlayback.includes(asset)) evidence.penFramesBeforePlayback.push(asset);
        }
      }
      if (step && !evidence.steps.includes(step)) evidence.steps.push(step);
      if (!video.hidden && !video.paused && video.readyState >= 2) {
        if (!["Follow solved path", "Close command", "Release command", "Isaac Sim recording"].includes(step)) {
          evidence.unexpected.push(step);
        }
        const rgb = document.querySelector('#fridge-views [data-view="rgb"]');
        if (rgb.getAttribute("aria-pressed") !== "true") evidence.wrongOverlay.push(stage);
        evidence.geometryAtStart[stage] ??= document.getElementById("fridge-geometry-state").textContent;
        const times = evidence.timestamps[stage] ??= [];
        if (!times.length || video.currentTime - times.at(-1) >= .10) times.push(video.currentTime);
      }
      requestAnimationFrame(sample);
    }
    requestAnimationFrame(sample);
  });
}

for (const [route, task, stages] of cases) {
  test(`${task} completes its ${stages} stages with synchronized RGB`, async ({ page }) => {
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await select(page, route, task);
    await expect(page.locator("#omni-execution-video")).not.toHaveAttribute("controls", "");
    if (task === "fanuc-pour") {
      await expectStudioInViewport(page);
      await expect(page.locator("#omni-picker button")).toHaveCount(4);
      await expect(page.getByRole("link", { name: "Meta-World", exact: true })).toHaveCount(0);
      await expect(page.locator("#fridge-optimizer-view h4")).toHaveText("Live 3D execution");
      await expect(page.locator("#fridge-path-viewport canvas")).toBeVisible();
      await expect(page.locator("#fridge-geometry-state")).toHaveText("Gripper open");
    }
    if (task === "fridge") await page.locator("#fridge-target-angle").selectOption("65");
    await watchExecution(page);
    const runAllLabel = "Run all stages";
    await page.getByRole("button", { name: runAllLabel, exact: true }).click();
    if (task === "fanuc-pour") await expectStudioInViewport(page);
    await expect(page.locator("#fridge-trace-status")).toContainText(`Completed ${stages} stages.`, { timeout: 57_000 });
    await expect(page.locator("#omni-stage-time")).toHaveText(`Stage ${stages} of ${stages}`);
    await expect(page.getByRole("button", { name: runAllLabel, exact: true })).toBeEnabled();
    const evidence = await page.evaluate(() => window.workbenchEvidence);
    expect(evidence.proposals).toBe(task !== "fanuc-pour");
    expect(evidence.steps).toContain("Live path solve");
    expect(evidence.unexpected).toEqual([]);
    expect(evidence.wrongOverlay).toEqual([]);
    const stageOrder = Array.from({ length: stages }, (_, index) => `Stage ${index + 1} of ${stages}`);
    expect(evidence.stages).toEqual(stageOrder);
    expect(evidence.runStages.filter(label => label.startsWith("Running")).map(label => label.split(" · ")[1]))
      .toEqual(stageOrder);
    expect(evidence.runActivities).toContain(task === "fanuc-pour" ? "Solving FANUC TCP waypoints…" : "Solving waypoints…");
    expect(evidence.runActivities).toContain("Executing the solved path…");
    expect(evidence.costsDuringSolve[stageOrder[0]]).toMatch(/^([\s\S]*\bdef )/);
    expect(evidence.costsDuringSolve[stageOrder[0]]).toContain("return ");
    if (task === "typing") {
      expect(evidence.costsDuringSolve[stageOrder[2]]).toContain("def stage_3_subgoal_constraint1(");
      expect(evidence.costsDuringSolve[stageOrder[2]]).toContain("def stage_3_subgoal_constraint2(");
    }
    await expect(page.locator("#omni-run-stage")).toHaveText(`Completed ${stages} stages.`);
    await expect(page.locator("#omni-run-elapsed")).toBeHidden();
    const rgbStages = task === "fridge" ? stageOrder.slice(0, -1) : stageOrder;
    expect(Object.keys(evidence.timestamps)).toEqual(rgbStages);
    expect(Object.values(evidence.timestamps).some(times => times.length >= 3)).toBe(true);
    if (task === "fridge") {
      expect(evidence.timestamps["Stage 3 of 4"][0]).toBeGreaterThanOrEqual(2.74);
      expect(evidence.timestamps["Stage 3 of 4"].at(-1)).toBeGreaterThan(3.75);
    }
    if (task === "typing") {
      for (const stage of stageOrder) expect(evidence.geometryAtStart[stage]).toMatch(/^Gripper closed/);
      const pressH = "Gripper closed · H pressed 2.0 mm";
      const pressI = "Gripper closed · I pressed 2.0 mm";
      expect(evidence.keyStates["Stage 1 of 4"]).toEqual(["Gripper closed"]);
      expect(evidence.keyStates["Stage 2 of 4"]).toContain(pressH);
      expect(evidence.keyStates["Stage 3 of 4"].at(-1)).toBe("Gripper closed");
      expect(evidence.keyStates["Stage 3 of 4"].join()).not.toContain("I pressed");
      expect(evidence.keyStates["Stage 4 of 4"]).not.toContain(pressH);
      await expect(page.locator("#fridge-geometry-state")).toHaveText(pressI);
    }
    if (task === "fanuc-pour") {
      expect(evidence.steps).toContain("Isaac Sim recording");
      expect(evidence.timestamps["Stage 1 of 9"][0]).toBeLessThan(.10);
      expect(evidence.timestamps["Stage 9 of 9"].at(-1)).toBeGreaterThan(19.7);
      await expect(page.locator("#omni-frame-time")).toHaveText("19.80 s");
      await expect(page.locator("#omni-frame-label")).toContainText("Isaac Sim recording");
      await expect(page.locator("#fridge-trace-status")).toContainText("Reproduced 2 TCP waypoints");
      await expect(page.locator("#omni-record-note")).toContainText("543 water particles");
      await expect(page.locator("#stage-cost-title")).toHaveText("Cost functions · saved subgoal");
      await expect(page.locator("#stage-cost-code")).toContainText("return 100.0 * np.sum");
      await page.locator("#omni-stage-source summary").click();
      await page.locator("#omni-source-select").selectOption("path_obj");
      await expect(page.locator("#omni-code")).toContainText("def objective(");
      await expect(page.locator("#omni-code")).toContainText("return cost");
      const geometry = page.locator("#fridge-geometry-state");
      const stageButtons = page.locator("#omni-stages button");
      await expect(geometry).toHaveText("Cup on table · gripper open");
      await stageButtons.nth(7).click();
      await expect(geometry).toHaveText("Cup on table · gripper open");
      await expect(page.locator("#omni-frame-time")).toHaveText("19.43 s");
      await stageButtons.nth(6).click();
      await expect(geometry).toHaveText("Cup grasped · tilt 0°");
      await stageButtons.nth(4).click();
      await expect(page.locator("#fridge-geometry-state")).toHaveText("Cup grasped · tilt 105°");
    }
    if (task === "pen") {
      expect(evidence.sawSeparateSensor).toBe(true);
      expect(evidence.penFramesBeforePlayback).toEqual(["assets/workbench/pen/motion-0.webp"]);
      expect(evidence.penRewinds).toEqual([]);
      expect(evidence.rgbAfter3D).toBe(false);
      expect(evidence.penGripAngles).toEqual(["90.0"]);
      expect(evidence.steps).toContain("Release command");
      expect(evidence.timestamps["Stage 4 of 4"][0]).toBeGreaterThanOrEqual(10.08);
      expect(evidence.timestamps["Stage 4 of 4"].at(-1)).toBeGreaterThan(12.05);
      await expect(page.locator("#omni-frame-time")).toHaveText("12.20 s");
      await expect(page.locator("#fridge-geometry-state")).toHaveText("Gripper open · pen in cup");
      await expect(page.locator("#fridge-constraints")).toContainText("Pen axis ⟂ cup-opening plane");
      await expect(page.getByText("Cup-opening normal", { exact: true })).toBeVisible();
      await page.locator("#omni-stage-source summary").click();
      await expect(page.locator("#omni-code")).toContainText("perpendicularity_cost");
    }
    expect(errors).toEqual([]);
  });
}

test("pen stage inspection keeps RGB at the last executed boundary", async ({ page }) => {
  let release3D;
  const waitFor3D = new Promise(resolve => { release3D = resolve; });
  await page.route("**/views/trajectory-view.js?v=15", async route => {
    await waitFor3D;
    await route.continue();
  });
  await select(page, "#omnigibson", "pen");
  const still = page.locator("#omni-rgb-frame");
  const clip = page.locator("#omni-execution-video");
  const stageButtons = page.locator("#omni-stages button");
  await stageButtons.nth(3).click();
  await expect(still).toHaveAttribute("src", /pen\/motion-0\.webp$/);
  await expect(clip).toBeHidden();

  await page.getByRole("button", { name: "Run all stages", exact: true }).click();
  try {
    await expect(page.locator("#fridge-trace-steps [aria-current]")).toHaveText("Follow solved path", { timeout: 25_000 });
    await expect(page.locator("#omni-run-stage")).toHaveText("Running · Stage 1 of 4 · Locate and grasp the pen");
    await expect(page.locator("#omni-run-activity")).toHaveText("Loading the 3D view…");
    const elapsed = page.locator("#omni-run-elapsed");
    const time = await elapsed.textContent();
    await expect(elapsed).not.toHaveText(time, { timeout: 2500 });
    await expect(still).toHaveAttribute("src", /pen\/motion-0\.webp$/);
    await expect(clip).toBeHidden();
    await expect(page.locator("#fridge-path-viewport canvas")).toHaveCount(0);
  } finally {
    release3D();
  }
  await expect(page.locator("#omni-stage-time")).toHaveText("Stage 2 of 4", { timeout: 35_000 });
  await stageButtons.nth(3).click();
  await expect(still).toHaveAttribute("src", /pen\/motion-3\.webp$/);
  await expect(clip).toBeHidden();
  await expect(page.locator("#omni-frame-time")).toHaveText("2.45 s");
});

test("task switching clears a pending run and restores the fridge candidate picker", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await select(page, "#omnigibson", "fridge");
  const candidates = page.locator('#fridge-views [data-view="candidates"]');
  await candidates.click();
  await expect(page.locator("#fridge-candidate-picker option")).toHaveCount(9);
  await page.locator('#omni-picker button[data-id="pen"]').click();
  await expect(page.locator("#omni-task")).toHaveText("Locate and grasp the pen");
  await candidates.click();
  await expect(page.locator("#fridge-candidate-picker option")).toHaveCount(18);
  await page.getByRole("button", { name: "Run all stages", exact: true }).click();
  await expect(page.locator("#fridge-run-proposals")).toBeVisible();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.locator("#omni-run-stage")).toHaveText("Stopped · Stage 1 of 4");
  await expect(page.locator("#omni-run-elapsed")).toBeHidden();
  await page.getByRole("button", { name: "Run all stages", exact: true }).click();
  await expect(page.locator("#fridge-run-proposals")).toBeVisible();
  await page.locator('#omni-picker button[data-id="fridge"]').click();
  await expect(page.locator("#omni-run-readout")).toBeHidden();
  await expect(page.getByRole("button", { name: "Run all stages", exact: true })).toBeEnabled();
  await candidates.click();
  await expect(page.locator("#fridge-candidate-picker option")).toHaveCount(9);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBe(0);
});

test("loading covers the workbench until the selected task's first frame is decoded", async ({ page }) => {
  let releaseFrame;
  const frameReady = new Promise(resolve => { releaseFrame = resolve; });
  await page.route("**/fanuc-pour/phase-0.webp", async route => {
    await frameReady;
    await route.continue();
  });
  const loading = page.locator("#workbench-loading");
  const content = page.locator("#workbench-content");
  await page.goto("#omnigibson");
  await page.locator('#omni-picker button[data-id="fanuc-pour"]').click();
  try {
    await expect(loading).toHaveText("Loading…");
    await expect(loading).toHaveCSS("background-color", "rgb(225, 227, 230)");
    await expect(content).toHaveAttribute("inert", "");
    await expect(content).toHaveAttribute("aria-busy", "true");
  } finally {
    releaseFrame();
  }
  await expect(loading).toBeHidden();
  await expect(content).not.toHaveAttribute("inert", "");
  await expect(content).toHaveAttribute("aria-busy", "false");
  await expect(page.locator("#fridge-trace-play")).toBeEnabled();
});
