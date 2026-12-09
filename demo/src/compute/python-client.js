const REQUEST_TIMEOUT_MS = 45_000;
const LOAD_TIMEOUT_MS = 120_000;
const SCIPY_REQUESTS = new Set(["prepare-solver", "fridge-path", "workbench-path", "workbench-goal"]);

/** Serialize through one dedicated Pyodide worker. Cancellation terminates that
 * worker because an active SciPy call cannot consume a new browser message. */
export function createPythonClient({ WorkerClass = globalThis.Worker } = {}) {
  let worker;
  let sequence = 0;
  const pending = new Map();

  function reset(owner, error) {
    if (worker !== owner) return;
    worker = undefined;
    owner.terminate();
    const requests = [...pending.values()];
    pending.clear();
    for (const request of requests) request.reject(error);
  }

  function openWorker() {
    const owner = new WorkerClass(new URL("./python-worker.js?v=6", import.meta.url));
    const fail = () => reset(owner, new Error("The Python worker could not start or decode a message."));
    owner.addEventListener("error", fail);
    owner.addEventListener("messageerror", fail);
    owner.addEventListener("message", ({ data }) => {
      if (worker !== owner) return;
      const reply = pending.get(data.id);
      if (!reply) return;
      if (data.progress) {
        try {
          reply.progress(data.progress);
        } catch (error) {
          reset(owner, error);
        }
        return;
      }
      if (data.error) {
        reset(owner, new Error(data.error));
      } else {
        pending.delete(data.id);
        reply.resolve(data.result);
      }
    });
    worker = owner;
    return owner;
  }

  return async function evaluate(payload, { onProgress, signal } = {}) {
    signal?.throwIfAborted();
    const owner = worker ?? openWorker();
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      const abort = () => reset(owner, signal.reason);
      const timeout = () => reset(owner, new Error("Python stopped responding."));
      const initialWait = SCIPY_REQUESTS.has(payload.type) ? LOAD_TIMEOUT_MS : REQUEST_TIMEOUT_MS;
      let timer = setTimeout(timeout, initialWait);

      const cleanup = () => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", abort);
      };
      signal?.addEventListener("abort", abort, { once: true });
      pending.set(id, {
        resolve(value) {
          cleanup();
          resolve(value);
        },
        reject(error) {
          cleanup();
          reject(error);
        },
        progress(value) {
          clearTimeout(timer);
          timer = setTimeout(timeout, value.phase === "loading-scipy" ? LOAD_TIMEOUT_MS : REQUEST_TIMEOUT_MS);
          onProgress?.(value);
        },
      });
      try {
        owner.postMessage({ id, payload, stream: Boolean(onProgress) });
      } catch (error) {
        reset(owner, error);
      }
    });
  };
}
