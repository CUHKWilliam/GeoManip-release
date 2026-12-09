import { expect, test } from "@playwright/test";

const cases = [
  ["#omnigibson", "fridge", 4], ["#omnigibson", "pen", 4], ["#omnigibson", "typing", 4],
  ["#omnigibson", "carrot", 4], ["#studio", "shelf-place", 3], ["#studio", "button-top", 4],
  ["#studio", "button-side", 4], ["#studio", "handle-press", 3],
];

async function select(page, route, task) {
  await page.goto(route || "#omnigibson");
  await page.locator(`#omni-picker button[data-id="${task}"]`).click();
  await expect(page.locator("#fridge-trace-play")).toHaveText(task === "carrot" ? "Run stage 1" : "Run");
  await expect(page.locator("#fridge-trace-play")).toBeEnabled();
}

async function watchExecution(page) {
  await page.evaluate(() => {
    const video = document.getElementById("omni-execution-video");
    window.workbenchEvidence = { proposals: false, unexpected: [], wrongOverlay: [], stages: [], steps: [],
      timestamps: {}, geometryAtStart: {}, rgbAfter3D: false, penGripAngles: [], keyStates: {},
      runStages: [], runActivities: [], penFramesBeforePlayback: [], penRewinds: [], sawSeparateSensor: false,
      carrotCutReachedAt: null };
    const rgbPanel = document.getElementById("omni-rgb-viewer");
    const optimizer = document.getElementById("fridge-optimizer-view");
    const geometryState = document.getElementById("fridge-geometry-state");
    const runStage = document.getElementById("omni-run-stage");
    const runActivity = document.getElementById("omni-run-activity");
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
        evidence.rgbAfter3D ||= rgbPanel.getBoundingClientRect().top >= optimizer.getBoundingClientRect().top;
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
        const waypointProgress = document.getElementById("fridge-execution-progress");
        if (document.querySelector('#omni-picker [data-id="carrot"][aria-pressed="true"]') &&
            stage === "Stage 4 of 4" && waypointProgress.value === waypointProgress.max) {
          evidence.carrotCutReachedAt ??= video.currentTime;
        }
        if (!["Follow solved path", "Close command", "Release command"].includes(step)) evidence.unexpected.push(step);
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
    if (task === "fridge") await page.locator("#fridge-target-angle").selectOption("65");
    await watchExecution(page);
    const runAllLabel = task === "carrot" ? "Run all stages" : "Run";
    await page.getByRole("button", { name: runAllLabel, exact: true }).click();
    await expect(page.locator("#fridge-trace-status")).toContainText(`Completed ${stages} stages.`, { timeout: 57_000 });
    await expect(page.locator("#omni-stage-time")).toHaveText(`Stage ${stages} of ${stages}`);
    await expect(page.getByRole("button", { name: runAllLabel, exact: true })).toBeEnabled();
    const evidence = await page.evaluate(() => window.workbenchEvidence);
    expect(evidence.proposals).toBe(true);
    expect(evidence.steps).toContain("Live path solve");
    expect(evidence.unexpected).toEqual([]);
    expect(evidence.wrongOverlay).toEqual([]);
    const stageOrder = Array.from({ length: stages }, (_, index) => `Stage ${index + 1} of ${stages}`);
    expect(evidence.stages).toEqual(stageOrder);
    expect(evidence.runStages.filter(label => label.startsWith("Running")).map(label => label.split(" · ")[1]))
      .toEqual(stageOrder);
    expect(evidence.runActivities).toContain("Solving waypoints…");
    expect(evidence.runActivities).toContain("Executing the solved path…");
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
    if (task === "carrot") {
      expect(evidence.steps).toContain("Close command");
      expect(evidence.geometryAtStart["Stage 2 of 4"]).toContain("Blade tilt from vertical: 90.0°");
      expect(evidence.geometryAtStart["Stage 3 of 4"]).toContain("Blade tilt from vertical: 0.0°");
      expect(evidence.carrotCutReachedAt).toBeGreaterThanOrEqual(8.55);
      expect(evidence.carrotCutReachedAt).toBeLessThan(8.80);
      await expect(page.locator("#omni-frame-time")).toHaveText("11.30 s");
      await expect(page.locator("#fridge-geometry-state")).toHaveText(
        "Jaw motion to knife axis: 90.0° · Blade tilt from vertical: 0.0° · blade to carrot axis: 90.0°");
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

for (const task of ["fridge", "pen", "carrot"]) {
  test(`${task} waits for each stage and resumes the solved state`, async ({ page }) => {
    await select(page, "#omnigibson", task);
    for (let number = 1; number <= 4; number++) {
      await page.getByRole("button", { name: `Run stage ${number}`, exact: true }).click();
      const readyLabel = task === "carrot" ? "Run all stages" : "Run";
      await expect(page.getByRole("button", { name: readyLabel, exact: true })).toBeEnabled({ timeout: 35_000 });
      await expect(page.locator("#omni-stage-time")).toHaveText(`Stage ${number} of 4`);
      await expect(page.locator("#omni-stages [data-complete]")).toHaveCount(number);
      await expect(page.locator("#fridge-trace-status")).toContainText(`Stage ${number} of 4 complete.`);
      if (task === "pen" && number === 2) {
        await expect(page.locator("#fridge-geometry-state")).toHaveText(
          "Pen tilt from vertical: 0.0° · jaw motion to pen axis: 90.0°");
      }
      if (task === "carrot") {
        const orientation = page.locator("#fridge-geometry-state");
        await expect(orientation).toContainText("Jaw motion to knife axis: 90.0°");
        if (number >= 2) await expect(orientation).toContainText("Blade tilt from vertical: 0.0°");
        await expect(page.locator("#omni-frame-time")).toHaveText(["3.60 s", "4.70 s", "6.10 s", "11.30 s"][number - 1]);
        expect(await page.locator("#omni-execution-video").evaluate(video => video.paused)).toBe(true);
      }
      if (number < 4) await expect(page.getByRole("button", { name: `Run stage ${number + 1}` })).toBeEnabled();
    }
    await expect(page.locator("#fridge-trace-status")).toContainText("Completed 4 stages.");
    if (task === "fridge") await expect(page.locator("#fridge-trace-status")).toContainText("Final door pose · 60°");
  });
}

test("pen stage inspection keeps RGB at the last executed boundary", async ({ page }) => {
  let release3D;
  const waitFor3D = new Promise(resolve => { release3D = resolve; });
  await page.route("**/views/trajectory-view.js?v=12", async route => {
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

  await page.getByRole("button", { name: "Run stage 1", exact: true }).click();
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
  await expect(page.getByRole("button", { name: "Run stage 2", exact: true })).toBeEnabled({ timeout: 35_000 });
  await expect(clip).toBeVisible();
  await expect.poll(() => clip.evaluate(video => video.paused)).toBe(true);
  await expect(page.locator("#omni-frame-time")).toHaveText("2.45 s");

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
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator("#fridge-run-proposals")).toBeVisible();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.locator("#omni-run-stage")).toHaveText("Stopped · Stage 1 of 4");
  await expect(page.locator("#omni-run-elapsed")).toBeHidden();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator("#fridge-run-proposals")).toBeVisible();
  await page.locator('#omni-picker button[data-id="fridge"]').click();
  await expect(page.locator("#omni-run-readout")).toBeHidden();
  await expect(page.getByRole("button", { name: "Run", exact: true })).toBeEnabled();
  await candidates.click();
  await expect(page.locator("#fridge-candidate-picker option")).toHaveCount(9);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBe(0);
});
