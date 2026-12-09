importScripts("./runtime-config.js");
const pyodideURL = new URL(self.GEOMANIP_PYODIDE_INDEX, self.location.href).href;
let runtime;
let pathSolver;
let loadingPathSolver;
let pending = Promise.resolve();

async function asset(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url}.`);
  return response.text();
}

async function openPython(platform, kind) {
  importScripts(pyodideURL + "pyodide.js");
  // Meta-World evaluates mask geometry before solving. Make NumPy available
  // for that step while the path solver continues loading SciPy.
  const packageToLoad = platform === "meta" || kind === "mask" ? "numpy" : "scipy";
  const [python, costs] = await Promise.all([
    loadPyodide({ indexURL: pyodideURL, packages: [packageToLoad] }),
    asset("../python/cost_runtime.py"),
  ]);
  python.runPython(costs);
  return python;
}

async function openPathSolver(pythonRuntime) {
  const scipy = pythonRuntime.then(async (python) => {
    await python.loadPackage("scipy");
    return python;
  });
  const [python, code, source, workbench] = await Promise.all([
    scipy, asset("../python/waypoint_solver.py"), asset("../assets/fridge/path-source.json"), asset("../python/subgoal_solver.py"),
  ]);
  python.runPython(code);
  python.runPython(workbench);
  const configure = python.globals.get("configure_waypoint_solver");
  try { return configure(source); }
  finally { configure.destroy(); }
}

function preparePathSolver() {
  return loadingPathSolver ??= openPathSolver(runtime).then((solver) => {
    pathSolver = solver;
    return solver;
  });
}

async function evaluateRequest(data) {
  try {
    const kind = data.payload.type;
    runtime ??= openPython(data.payload.platform, kind);
    if (kind === "prepare-solver") {
      await preparePathSolver();
      self.postMessage({ id: data.id, result: null });
      return;
    }
    const goal = kind === "workbench-goal";
    const live = goal || kind === "fridge-path" || kind === "workbench-path";
    if (live && !pathSolver && data.stream) self.postMessage({ id: data.id, progress: { phase: "loading-scipy" } });
    const python = await runtime;
    if (live) await preparePathSolver();
    const evaluate = goal ? python.globals.get("solve_workbench_goal") : live ? pathSolver : python.globals.get("evaluate");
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
  // Start fetching the solver while the UI is showing mask proposals. Evaluation
  // requests still run in order and wait for their own dependencies.
  if (data.payload.type === "prepare-solver") {
    void evaluateRequest(data);
  } else {
    pending = pending.then(() => evaluateRequest(data));
  }
});
