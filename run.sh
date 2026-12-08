#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

usage() {
    cat <<'HELP'
Usage: ./run.sh COMMAND

  demo                           Build and serve the browser demo
  check                          Run core, asset, and numerical checks
  verify [PLAYWRIGHT_ARGS...]    Run checks and Chrome browser tests
  metaworld                      Reproduce and compare all six Meta-World reference trials
  metaworld TASK [OPTIONS...]    Replay one native task and record RGB by default

Use Node.js 20+ and Python 3.10+ for the workbench.
Browser verification uses an installed Google Chrome.
Native replay uses the Linux prerequisites in reproduction/README.md.
HELP
}

run_checks() {
    local venv="$root/demo/.venv"
    if [[ ! -x "$venv/bin/python" ]]; then
        python3 -m venv "$venv"
    fi
    "$venv/bin/python" -m pip install --disable-pip-version-check -q -r demo/requirements-test.txt
    export PATH="$venv/bin:$PATH"
    python -m unittest discover -s tests -v
    npm --prefix demo run check
    npm --prefix demo run test:native
}

run_metaworld() {
    local output="$root/reproduction/output/replay"
    export GEOMANIP_RUNTIME="${GEOMANIP_RUNTIME:-$root/reproduction/runtime}"
    reproduction/metaworld/setup.sh
    if (( $# )); then
        exec reproduction/metaworld/run.sh --output "$output" "$@"
    fi

    reproduction/metaworld/run.sh shelf-place --seed 0 --no-video --check-reference --output "$output"
    reproduction/metaworld/run.sh button_press_topdown --seed 0 --no-video --check-reference --output "$output"
    reproduction/metaworld/run.sh button_press_side --seed 1 --no-video --check-reference --output "$output"
    reproduction/metaworld/run.sh handle_press --seed 0 --no-video --check-reference --output "$output"
    reproduction/metaworld/run.sh assembly --seed 0 --no-video --check-reference --output "$output"
    reproduction/metaworld/run.sh basketball --seed 0 --no-video --check-reference --output "$output"
    printf 'All six native trials matched the reference. Metrics are in %s\n' "$output"
}

mode="${1:-help}"
if (( $# )); then shift; fi
case "$mode" in
    demo) exec npm --prefix demo run dev ;;
    check) run_checks ;;
    verify)
        run_checks
        npm --prefix demo ci
        python demo/tools/fetch_pyodide.py
        GEOMANIP_RUNTIME=local exec npm --prefix demo run test:browser -- --fully-parallel "$@"
        ;;
    metaworld) run_metaworld "$@" ;;
    help|-h|--help) usage ;;
    *)
        printf 'Unknown command: %s\n' "$mode" >&2
        usage >&2
        exit 2
        ;;
esac
