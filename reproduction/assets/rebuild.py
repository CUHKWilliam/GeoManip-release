"""Rebuild the workbench manifests and optional masks from bundled inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

from layout import RELEASE


def run(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)], check=True)


def check_release():
    if not (RELEASE / "geometry_parser.py").is_file():
        raise SystemExit(f"The checkout at {RELEASE} is incomplete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-checkpoint", type=Path, help="Official SAM ViT-B checkpoint for optional regeneration")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    check_release()
    for script in ("site_omnigibson_sources.py", "site_fridge_live_source.py", "site_workbench_costs.py",
                   "site_omni_frames.py", "site_fridge_parts.py"):
        run(script)
    if args.sam_checkpoint:
        if not args.sam_checkpoint.is_file():
            parser.error("SAM checkpoint not found")
        run("site_fridge_sam.py", "--model", "vit_b", "--checkpoint", args.sam_checkpoint, "--device", args.device)
        for group in ("omni", "meta"):
            run("site_workbench_assets.py", "--group", group, "--checkpoint", args.sam_checkpoint, "--device", args.device)
    print("Rebuilt the demo data. Run npm --prefix demo run check from the repository root.")


if __name__ == "__main__":
    main()
