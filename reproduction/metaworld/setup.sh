#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime="${GEOMANIP_RUNTIME:-$here/../runtime}"
source="${GEOMANIP_UPSTREAM:-$here/../..}"
meta_v2="a98086ababc81560772e27e7f63fe5d120c4cc50"
mw="metaworld_experiment/metaworld2/metaworld"
mkdir -p "$runtime/downloads"
runtime="$(realpath "$runtime")"

fetch() {
    if [[ ! -s "$2" ]]; then
        curl -fLsS --retry 2 "$1" -o "$2.partial"
        mv "$2.partial" "$2"
    fi
}

if [[ ! -f "$source/path_solver.py" || ! -d "$source/$mw" ]]; then
    printf 'Expected a GeoManip source checkout at %s.\n' "$source" >&2
    exit 1
fi
source="$(realpath "$source")"

if [[ ! -d "$runtime/mujoco210" ]]; then
    fetch "https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz" "$runtime/downloads/mujoco210.tar.gz"
    tar -xzf "$runtime/downloads/mujoco210.tar.gz" -C "$runtime"
fi

if [[ ! -f /usr/include/GL/glew.h || ! -f /usr/include/GL/glu.h ]]; then
    if [[ ! -f "$runtime/glew/usr/include/GL/glew.h" || ! -f "$runtime/glew/usr/include/GL/glu.h" ]]; then
        (
            cd "$runtime/downloads"
            apt-get download libglew-dev libglu1-mesa-dev
            for package in libglew-dev_*.deb libglu1-mesa-dev_*.deb; do
                dpkg-deb -x "$package" "$runtime/glew"
            done
        )
    fi
fi

installed_requirements="$runtime/.python-requirements"
if [[ "${1:-}" == "--reuse-env" ]]; then
    if [[ ! -x "$runtime/venv/bin/python" ]]; then
        printf 'No Python environment to reuse in %s.\n' "$runtime" >&2
        exit 1
    fi
elif [[ ! -x "$runtime/venv/bin/python" ]] || ! cmp -s "$here/requirements.txt" "$installed_requirements"; then
    python_bin="${GEOMANIP_PYTHON:-python3.10}"
    if "$python_bin" -m venv "$runtime/venv"; then
        "$runtime/venv/bin/python" -m pip install -r "$here/requirements.txt"
    else
        "$python_bin" -m venv --without-pip "$runtime/venv"
        python3 -m pip --python "$runtime/venv/bin/python" install -r "$here/requirements.txt"
    fi
    cp "$here/requirements.txt" "$installed_requirements.partial"
    mv "$installed_requirements.partial" "$installed_requirements"
fi

overlay="$runtime/replay"
mkdir -p "$overlay/$mw"
cp -a "$source/$mw/." "$overlay/$mw/"
patch --batch --forward --quiet -d "$overlay" -p1 < "$here/replay.patch"
textures="$overlay/$mw/envs/assets_v2/textures"
mkdir -p "$textures"
for name in floor2 metal metal1 metal2 wood1 wood2; do
    fetch "https://raw.githubusercontent.com/Farama-Foundation/Metaworld/$meta_v2/metaworld/envs/assets_v2/textures/$name.png" "$textures/$name.png"
done
