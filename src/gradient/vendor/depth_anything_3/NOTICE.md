# Vendored Depth Anything 3 code

This folder is an unmodified subset of the official Depth Anything 3 code
(https://github.com/ByteDance-Seed/depth-anything-3, commit 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4),
Copyright (c) 2025 ByteDance Ltd. and/or its affiliates, licensed under the Apache License 2.0 (`LICENSE` here).

Kept: the network (`model/`: DINOv2 backbone, DPT / DualDPT heads, camera encoder and decoder), the utilities it
imports (`utils/alignment.py`, `constants.py`, `geometry.py`, `logger.py`, `ray_utils.py`), `cfg.py`, and the
configs of the six public models. Left out: the API, exporters, Gaussian-splatting head, apps, benchmarks and
services, which pull in dependencies inference does not need. The same subset as the TextureMapGen Unity package.

Added: `__init__.py` (a comment, so the copy is a regular package) and this notice. No upstream file was changed.

GRADIENT puts this folder's parent on `sys.path` when it loads a DA3 model (`gradient.ai.lab.depth`), because the
code and its configs import `depth_anything_3.*` by absolute name. The weights are not included: download them in
the Models tab (Depth Anything 3 Small, Base, Mono Large: Apache-2.0; Large, Giant, Nested: CC BY-NC 4.0).
