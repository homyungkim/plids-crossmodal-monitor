# PL-IDS: Cross-Modal Trustworthiness Monitoring for Perception Security

Code, notebooks and results for the paper (data: [doi:10.5281/zenodo.23150979](https://doi.org/10.5281/zenodo.23150979))

> H.M. Kim, **Cross-Modal Trustworthiness Monitoring for Execution-Stage Perception Security in Autonomous Systems**, submitted to the *Journal of Information Security and Applications* (2026).

> **Patent notice.** The method implemented here is protected by Korean Patent No. 10-3043260 (registered 30 October 2026; application KR 10-2026-0083101). The code is released for **noncommercial** research, teaching and evaluation under the PolyForm Noncommercial License 1.0.0, whose patent licence is limited to noncommercial use. Commercial use requires a separate licence; contact homyung.kim@gmail.com.

PL-IDS is a perception-layer intrusion detection monitor. It uses only the **final detections** of an independent camera detector and LiDAR detector plus their calibration (no model internals, no retraining), projects LiDAR boxes into the image, associates the two detection sets, and combines four bounded consistency components into a trustworthiness score

`T(t) = R_obj^α · R_spatial^α · R_conf^α · R_exp^α` (α = 1/4),

where `R_exp` weights each unmatched detection by the probability, estimated on benign data, that a detection of its kind is seen by the other sensor. The monitor is evaluated against sensor-level attacks applied to raw images and point clouds (patches, occlusion, phantom images, LiDAR injection/removal/shift, coordinated camera–LiDAR phantoms with registration error, a monitor-aware attacker and coordinated hiding) on nuScenes and KITTI.

## Main results (held-out round)

| | nuScenes (YOLOv8-L + SECOND-MH) | KITTI (YOLOv8-L + SECOND, benign-recalibrated) |
|---|---|---|
| Unilateral attacks, AUROC [95% CI] | **0.771** [0.745–0.799] (frame-level v1: 0.663) | **0.781** [0.747–0.815] (v1: 0.692) |
| Coordinated phantom, AUROC σ = 2.0 → 0.25 m | 0.756 → 0.563 | 0.819 → 0.597 |
| Monitor-aware attacker (σ ≤ 0.1 m) | 0.53–0.54 (chance) | 0.61–0.62 |
| Benign FPR at the calibrated threshold | 0.076 (frame), 0.048 (2-of-3 rule) | 0.033 |
| Monitor latency (1 CPU thread) | 1.23 ms per frame | – |

Detection metrics use only attacks that changed the detector output (positives) and the benign versions of the same frames (negatives); confidence intervals are scene/drive-level cluster bootstraps. Full tables: `results/eval/` (as produced by NB-3) and `results/supplementary/` (recomputed by `scripts/reproduce_tables.py`).

## Repository layout

```
xmodal_common.py           shared library: data loaders, detector wrappers, monitor (v1 and v2), attacks, statistics
notebooks/
  NB1_benign_detections_GPU.ipynb   benign detections (YOLOv8-L/S, PointPillars, SECOND) + attack banks
  NB2_sensor_attacks_GPU.ipynb      sensor-level attacks on raw data, re-detection (held-out round)
  NB3_monitor_evaluation_CPU.ipynb  monitor scores, baselines, statistics, all tables
  NB4_figures_tables_CPU.ipynb      figures and results_for_manuscript.md
  NB5_sweep_ablation_GPU.ipynb      1- vs 10-sweep LiDAR ablation on nuScenes-mini
configs/
  frozen_parameters.json   monitor / attack / split parameters (frozen before the held-out round)
  dev_split.json           frames and scenes of the development round (excluded from the held-out round)
  env_report.json          exact software and hardware versions of the runs
results/
  eval/                    tables, thresholds and figure data written by NB-3
  supplementary/           tables recomputed from frame_scores.csv by scripts/reproduce_tables.py
  figures/                 evasion-cost curve, ROC, temporal trajectories
  results_for_manuscript.md
scripts/reproduce_tables.py  recompute the tables from frame_scores.csv (CPU only, < 2 min)
```

## Reproducing the tables without a GPU (recommended for reviewers)

1. Download `nb3_scores/frame_scores.csv.gz` from the data bundle (Zenodo, DOI: [10.5281/zenodo.23150979](https://doi.org/10.5281/zenodo.23150979)).
2. `pip install numpy scipy pandas scikit-learn`
3. `python scripts/reproduce_tables.py --scores frame_scores.csv.gz`

The script prints the pooled baseline AUROCs next to the values in `results/eval/table13_baselines.csv` (they match exactly) and writes per-condition, transfer and temporal-rule tables to `results/reproduced/`.

## Reproducing the full pipeline (Kaggle, GPU T4)

All experiments were run in Kaggle notebooks (Python 3.13, PyTorch 2.11 + CUDA 12.8, spconv 2.3.8, OpenPCDet commit `233f849`, Ultralytics 8.4.172; see `configs/env_report.json`).

| Step | Notebook | Kaggle inputs | Accelerator | Output dataset |
|---|---|---|---|---|
| 1 | NB-1 | nuScenes keyframes mirror, KITTI 3D object mirror, OpenPCDet checkpoints | GPU T4 | `xmodal-nb1-output` |
| 2 | NB-2 | same + `xmodal-nb1-output` | GPU T4 | `xmodal-nb2-heldout` |
| 3 | NB-3 | `xmodal-nb1-output`, `xmodal-nb2-heldout` | CPU | `xmodal-nb3-output` |
| 4 | NB-4 | `xmodal-nb3-output` | CPU | figures, `results_for_manuscript.md` |
| 5 (optional) | NB-5 | nuScenes-mini (with sweeps), checkpoints, `xmodal-nb1-output` | GPU T4 | `out/nb5/` |
| 6 (optional) | NB-6 | nuScenes keyframes, checkpoints, `xmodal-nb1-output`, `xmodal-nb3-output`, `xmodal-nb2-heldout` | GPU T4 | `out/nb6/` (object-level persistence, Section 8.5; results in `results/nb6/`) |

Data sources (not redistributed here; please obtain them under their own licences):
- nuScenes v1.0 (CC BY-NC-SA 4.0): https://www.nuscenes.org — Kaggle keyframe mirror used: `sahangunasekara92/nuscenes-v1-0-full-keyframes`; nuScenes-mini: `aadimator/nuscenes-mini`
- KITTI 3D object detection (CC BY-NC-SA 3.0): https://www.cvlibs.net/datasets/kitti — Kaggle mirror used: `garymk/kitti-3d-object-detection-dataset`
- Pretrained detectors (inference only, not redistributed): OpenPCDet model zoo (https://github.com/open-mmlab/OpenPCDet) — `pointpillar_7728.pth`, `second_7862.pth`, `pp_multihead_nds5823_updated.pth`, `cbgs_second_multihead_nds6229_updated.pth`; Ultralytics YOLOv8-L/S (downloaded automatically).

Create one private Kaggle dataset with the four OpenPCDet checkpoints, attach the inputs listed above with *Add Input*, and run *Save Version → Save & Run All*. The notebooks find the inputs automatically, resume after interruptions, and write an environment report.

## Evaluation protocol in brief

- **Development vs held-out.** The monitor revision (two-level association, `R_exp`, weights) and the attack intensities were fixed on benign calibration frames and a development round of attacks; all reported results come from a disjoint held-out round (`configs/dev_split.json` lists the excluded frames).
- **Calibration.** The threshold τ_T is the 5% FPR point on benign nuScenes calibration scenes; the counterpart table π is cross-fitted over five scene folds for the calibration frames.
- **Positives.** Only detector-successful attacks; attack success rates are reported separately.

## Licences

- Code (`*.py`, notebooks): PolyForm Noncommercial License 1.0.0, see `LICENSE`. Noncommercial use (research, teaching, peer review, reproduction of the paper) is permitted; the included patent licence covers noncommercial use only. Commercial use requires a separate licence (Korean Patent No. 10-3043260).
- Derived results and data bundle (detections, scores, tables): CC BY-NC-SA 4.0, see `DATA_LICENSE.md`; they are derived from nuScenes and KITTI and inherit their non-commercial share-alike terms.
- Derived data bundle (detections, attack manifests, per-frame scores): Zenodo, https://doi.org/10.5281/zenodo.23150979 (CC BY-NC-SA 4.0).

## Citation

See `CITATION.cff`. Please cite the paper if you use the code or data.
