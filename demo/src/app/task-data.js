const dataCache = new Map();

async function read(path) {
  const response = await fetch(`assets/workbench/${path}`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${path}.`);
  return response.json();
}

export function loadWorkbench(task, platform) {
  if (!dataCache.has(task.id)) {
    dataCache.set(task.id, (async () => {
      if (task.platform === "fanuc") {
        const [data, fanucScene] = await Promise.all([read(`${task.id}/task.json?v=2`), read(`${task.id}/scene.json?v=2`)]);
        return { ...data, fixture: { ...data.fixture, fanucScene, coordinates: data.source } };
      }
      if (platform === "meta") return read(`${task.id}/task.json`);
      const [vision, costs] = await Promise.all([read(`${task.id}/vision.json`), read(`${task.id}/costs.json`)]);
      const stages = task.phases.map((phase, index) => ({ ...phase, motion: vision.motion[index],
        programs: costs.costs[index], action: phase.action ?? (index === 0 ? (task.id === "typing" ? "close" : "grasp") : undefined) }));
      return { platform, perception: vision.perception, fixture: costs.fixture, stages };
    })().catch((error) => {
      dataCache.delete(task.id);
      throw error;
    }));
  }
  return dataCache.get(task.id);
}

export function prepareWorkbench(task, data, repository, sources) {
  const meta = data.platform === "meta";
  const fanuc = data.platform === "fanuc";
  const programURL = meta ? `${repository}vlm_query/${data.case}/` :
    `assets/workbench/${task.id}/${fanuc ? "task.json" : "costs.py"}`;
  const exportSource = (program, key, title) => {
    const length = program.source.split("\n").length;
    const url = meta ? programURL + program.file : programURL;
    sources[key] = { title, source: program.source, url, line: 1,
      provenance: program.provenance ?? (meta ? "Released GeoManip code for this Meta-World task." :
        "Executable reconstruction using the task geometry and relations in the paper."),
      blocks: [{ title, first: 1, last: length }] };
    return { ...program, key, title };
  };

  if (fanuc) {
    const stages = data.stages.map((phase) => {
      const program = exportSource({ source: phase.subgoalSource,
        provenance: "Objective saved by the original FANUC planner." }, `${task.id}-${phase.id}`, "Original subgoal objective");
      return { ...phase, costKeys: [program.key], code: [program.key, "path_solver", "path_obj"] };
    });
    return { ...data, stages, keepExecutionFrame: true, maxPlaybackRate: 1 };
  }

  const perception = { ...data.perception, platform: data.platform,
    parts: data.perception.parts.map((part, index) => part.source ?
      { ...part, program: exportSource(part, `mask-${task.id}-${index}`, `Refine ${part.label}`) } : part) };
  const stages = data.stages.map((phase) => {
    const released = phase.record?.functions ?? [];
    const names = phase.programs ?? released.filter(({ kind }) => kind === "subgoal");
    const programs = names.map((f) => exportSource(f, `${task.id}-${f.name}`, f.title ?? phase.title));
    const path = released.find(({ kind }) => kind === "path");
    const pathProgram = path ? exportSource(path, `${task.id}-${path.name}`, "Published path constraint") : undefined;
    const costKeys = [...programs.map(({ key }) => key), ...(pathProgram ? [pathProgram.key] : [])];
    return { ...phase, programs, pathProgram, costKeys, frame: task.id,
      parts: phase.parts ?? perception.parts.map(({ label }) => label),
      note: phase.note ?? (phase.action ? "Run the published grasp or release command." :
        "Evaluate the released constraint on the registered Meta-World geometry."),
      code: [...costKeys, "parser", meta ? "mw_register" : "segment",
        "path_solver", "path_obj", meta ? "mw_interpolation" : "queue"] };
  });
  const referenceTiming = ["pen", "carrot"].includes(task.id);
  return { platform: data.platform, fixture: data.fixture, perception, stages,
    video: meta ? `${task.id}.mp4` : `workbench/${task.id}/motion.mp4`,
    keepExecutionFrame: referenceTiming, maxPlaybackRate: referenceTiming ? 1 : undefined };
}
