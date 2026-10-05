# Execution environment

Values written by the first cell of NB-1 (`configs/env_report.json`).

| Item | Version |
|---|---|
| Platform | Kaggle notebook, NVIDIA Tesla T4 (16 GB), Intel Xeon 2.0 GHz, 33.7 GB RAM |
| Python | 3.13.15 |
| PyTorch | 2.11.0 + CUDA 12.8 |
| spconv | 2.3.8 (spconv-cu124 wheel) |
| OpenPCDet | commit 233f849829b6ac19afb8af8837a0246890908755 (built from source in NB-1/NB-2) |
| Ultralytics | 8.4.172 (YOLOv8-L / YOLOv8-S, COCO weights) |
| NumPy / SciPy / scikit-learn | 2.1.3 / 1.16.3 / 1.6.1 |

The datasets are read with the lightweight loaders in `xmodal_common.py` (no nuscenes-devkit needed).
All random sampling (scene split, frame subsets) and attack placement use seed 2026 with per-frame deterministic
generators, so results do not depend on processing order. GPU inference itself is not guaranteed to be bit-exact
across hardware.

Recompute-only requirements (`scripts/reproduce_tables.py`): numpy, scipy, pandas, scikit-learn.
