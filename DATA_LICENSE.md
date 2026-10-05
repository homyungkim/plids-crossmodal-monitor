# Licence of derived data and results

The files in `results/` and the data bundle published on Zenodo (detections, attack manifests, per-frame monitor
scores, attack banks, tables) are derived from the nuScenes dataset (CC BY-NC-SA 4.0) and the KITTI dataset
(CC BY-NC-SA 3.0). They are released under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International licence (CC BY-NC-SA 4.0)**: https://creativecommons.org/licenses/by-nc-sa/4.0/

No raw images or point clouds are redistributed. The attack banks (`banks_*.npz`) contain small vehicle image crops
(96×128 px) and normalised vehicle point clusters extracted from the datasets; they are provided only to reproduce the
attacks and are subject to the same licence.

When using these data, please also cite and comply with the terms of the original datasets:
- H. Caesar et al., nuScenes: A multimodal dataset for autonomous driving, CVPR 2020.
- A. Geiger, P. Lenz, R. Urtasun, Are we ready for autonomous driving? The KITTI vision benchmark suite, CVPR 2012.
