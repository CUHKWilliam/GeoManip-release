"""Populate the optional self-hosted browser runtime with hash-checked files."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "tools/pyodide-runtime.json").read_text())
VERSION = PIN["version"]
CACHE = ROOT / ".cache/pyodide" / VERSION
INDEX = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"


def fetch(item):
    name, digest = item
    if Path(name).name != name:
        raise ValueError(f"Unexpected runtime filename {name!r}")
    target = CACHE / name
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
        return
    with urlopen(INDEX + name, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    with NamedTemporaryFile(dir=CACHE, delete=False) as output:
        output.write(data)
        partial = Path(output.name)
    partial.replace(target)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, PIN["core"].items()))
        packages = json.loads((CACHE / "pyodide-lock.json").read_text())["packages"]
        pending = ["numpy", "scipy"]
        files = {}
        while pending:
            package = packages[pending.pop()]
            filename = package["file_name"]
            if filename in files:
                continue
            files[filename] = package["sha256"]
            pending.extend(package["depends"])
        list(pool.map(fetch, files.items()))
    print(f"Verified {len(PIN['core']) + len(files)} files for Pyodide {VERSION}.")


if __name__ == "__main__":
    main()
