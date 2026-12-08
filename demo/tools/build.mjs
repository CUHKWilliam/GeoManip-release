import { cp, mkdir, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const target = path.join(root, "dist");
const staging = path.join(root, `.build-${process.pid}`);
const pyodide = "0.27.7";
const local = path.join(root, ".cache", "pyodide", pyodide);
const localRuntime = process.env.GEOMANIP_RUNTIME === "local";

await mkdir(staging);
try {
  await cp(path.join(root, "src"), staging, { recursive: true });
  await cp(path.join(root, "public"), staging, { recursive: true });
  if (localRuntime) {
    await stat(path.join(local, "pyodide-lock.json"));
    await cp(local, path.join(staging, "vendor/pyodide"), { recursive: true });
  }
  const index = localRuntime ? "../vendor/pyodide/" : `https://cdn.jsdelivr.net/pyodide/v${pyodide}/full/`;
  await writeFile(path.join(staging, "compute/runtime-config.js"),
    `self.GEOMANIP_PYODIDE_INDEX = ${JSON.stringify(index)};\n`);
  await rm(target, { recursive: true, force: true });
  await rename(staging, target);
  console.log(`Built dist/ with Pyodide ${pyodide} (${localRuntime ? "local" : "CDN"}).`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
