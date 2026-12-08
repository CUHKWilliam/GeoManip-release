import assert from "node:assert/strict";
import test from "node:test";
import { createPythonClient } from "../src/compute/python-client.js";
import { mediaProgress } from "../src/views/rgb-player.js";

class FakeWorker extends EventTarget {
  static instances = [];
  constructor() {
    super();
    this.messages = [];
    FakeWorker.instances.push(this);
  }
  postMessage(message) {
    this.messages.push(message);
  }
  respond(data) {
    this.dispatchEvent(new MessageEvent("message", { data }));
  }
  terminate() {
    this.terminated = true;
  }
}

test("RGB progress clamps pre-roll and overrun to the executed clip", () => {
  assert.equal(mediaProgress(2.7, 2.75, 4.05), 0);
  assert.equal(mediaProgress(3, 2, 4), .5);
  assert.equal(mediaProgress(4.2, 2.75, 4.05), 1);
  assert.throws(() => mediaProgress(3, 3, 3), RangeError);
});

test("cancelling a request retires its worker and ignores a late old response", async () => {
  const evaluate = createPythonClient({ WorkerClass: FakeWorker });
  const run = new AbortController();
  const first = evaluate({ type: "fridge-path" }, { signal: run.signal });
  const old = FakeWorker.instances.at(-1);
  run.abort();
  await assert.rejects(first, { name: "AbortError" });
  assert(old.terminated);

  const next = evaluate({ type: "mask" });
  const current = FakeWorker.instances.at(-1);
  const { id } = current.messages[0];
  old.respond({ id, error: "stale worker" });
  current.respond({ id, progress: { phase: "solving" } });
  current.respond({ id, result: { pixels: 242 } });
  assert.deepEqual(await next, { pixels: 242 });
  assert.equal(current.terminated, undefined);
});
