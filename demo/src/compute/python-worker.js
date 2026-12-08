importScripts("./runtime-config.js");
const pyodideURL = new URL(self.GEOMANIP_PYODIDE_INDEX, self.location.href).href;
let runtime;
let pathSolver;
let pending = Promise.resolve();

async function asset(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url}.`);
  return response.text();
}

async function openPython() {
  importScripts(pyodideURL + "pyodide.js");
  const python = await loadPyodide({ indexURL: pyodideURL });
  await python.loadPackage("numpy");
  python.runPython(await asset("../python/cost_runtime.py"));
  return python;
}

async function openPathSolver(python) {
  const [code, source, workbench] = await Promise.all([
    asset("../python/waypoint_solver.py"), asset("../assets/fridge/path-source.json"), asset("../python/subgoal_solver.py"),
    python.loadPackage("scipy"),
  ]);
  python.runPython(code);
  python.runPython(workbench);
  const configure = python.globals.get("configure_waypoint_solver");
  try { return configure(source); }
  finally { configure.destroy(); }
}

async function evaluateRequest(data) {
  try {
    runtime ??= openPython();
    const python = await runtime;
    const kind = data.payload.type;
    const goal = kind === "workbench-goal";
    const live = goal || kind === "fridge-path" || kind === "workbench-path";
    if (live && !pathSolver && data.stream) self.postMessage({ id: data.id, progress: { phase: "loading-scipy" } });
    if (live) await (pathSolver ??= openPathSolver(python));
    const evaluate = goal ? python.globals.get("solve_workbench_goal") : live ? await pathSolver : python.globals.get("evaluate");
    if (live && data.stream) self.postMessage({ id: data.id, progress: { phase: "solving" } });
    const progress = data.stream ? (value) => self.postMessage({ id: data.id, progress: JSON.parse(value) }) : null;
    let result;
    try { result = JSON.parse(evaluate(JSON.stringify(data.payload), progress)); }
    finally { if (!live || goal) evaluate.destroy(); }
    self.postMessage({ id: data.id, result });
  } catch (error) {
    self.postMessage({ id: data.id, error: error.message });
  }
}

self.addEventListener("message", ({ data }) => {
  pending = pending.then(() => evaluateRequest(data));
});
