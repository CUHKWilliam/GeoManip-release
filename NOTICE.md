# Source and asset provenance

The base demo source is the deployed study artifact at commit `271d86afa73e6d213faf03b454835f4c09c40250`. This candidate reorganizes that artifact and retains upstream attribution.

| Material | Origin | Notice |
| --- | --- | --- |
| GeoManip Python excerpts, constraint programs, and extracted solver definitions | [GeoManip-release at 34e5c85](https://github.com/CUHKWilliam/GeoManip-release/tree/34e5c859534bbf93e777f73483e99416ee559566) | The pinned root has no repository-wide license file. Confirm the release terms for these files with the rights holders before public redistribution. |
| OmniGibson RGB clips and derived frames | [GeoManip project](https://geoconstraintmanip.github.io/) | Original paper demonstrations, with derived stills and overlays. Confirm the footage terms separately from the code. |
| Meta-World replay inputs | Traces regenerated from the pinned release and its Meta-World V2 fork | The vendored simulator's MIT notice is in `reproduction/licenses/metaworld-MIT.txt`. The release cache and footage attribution still apply to derived captures. |
| Three.js r170 and controls/loaders | [Three.js r170](https://github.com/mrdoob/three.js/tree/r170) | MIT. The notice is in `public/vendor/three/LICENSE`. |
| Geist and Geist Mono 1.9.2 | [Geist](https://github.com/vercel/geist-font) | SIL Open Font License 1.1. The notice is in `public/vendor/geist/LICENSE`. |
| Fetch gripper STL meshes | [Fetch Robotics package declaration](https://github.com/fetchrobotics/fetch_ros/blob/d22b98f6c21577895f4d2e3a8bd54e329083732b/fetch_description/package.xml) | CC BY-NC-SA 4.0. The license text is alongside the assets. The renderer has a procedural fallback if the meshes are omitted. |
| Pyodide 0.27.7 and numeric wheels | [Pyodide](https://pyodide.org/en/0.27.7/usage/downloading-and-deploying.html) | Runtime obtained from the pinned upstream distribution. Package notices accompany their respective distributions. |
| SAM ViT-B | [Meta Segment Anything](https://github.com/facebookresearch/segment-anything) | Optional offline asset-generation dependency. The checkpoint and SAM code are fetched separately. |

This is a source release candidate for review. An app-level license is a maintainer decision. This file records where the materials were obtained and the terms identified for third-party components.
