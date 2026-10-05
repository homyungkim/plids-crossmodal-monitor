"""xmodal_common.py — shared code for the Kaggle notebooks NB-1..NB-4.

Cross-Modal Trustworthiness Monitoring (JISA manuscript v4).
Pure NumPy/SciPy except the detector wrappers (torch / ultralytics / OpenPCDet are imported lazily).

Sections
  1. configuration & IO helpers
  2. geometry (quaternions, boxes, projection, points-in-box)
  3. dataset adapters: nuScenes (JSON tables, no devkit needed) and KITTI
  4. detector wrappers (YOLOv8, OpenPCDet)
  5. attack primitives (camera / LiDAR / benign corruptions)
  6. monitor: association, components, aggregation, baselines
  7. statistics: ROC/AUROC, threshold at FPR budget, cluster bootstrap, Cliff's delta, Holm
"""
from __future__ import annotations
import json, os, math, time, gzip, glob, hashlib
from dataclasses import dataclass
import numpy as np

# =====================================================================
# 1. configuration & IO
# =====================================================================
DEFAULT_CFG = {
    "seed": 2026,
    "paths": {
        "nusc_root": "/kaggle/input/nuscenes-v1-0-full-keyframes",
        "nusc_version": "v1.0-trainval",
        "nusc_mini_root": "/kaggle/input/nuscenes-mini",
        "kitti_root": "/kaggle/input/kitti-3d-object-detection-dataset",
        "openpcdet": "/kaggle/working/OpenPCDet",
        "ckpt_dir": "/kaggle/input/openpcdet-pretrained",
        "out": "/kaggle/working/out",
        "prev_outputs": [],          # e.g. ["/kaggle/input/xmodal-nb1-output"] to resume / chain notebooks
    },
    "split": {"nusc_cal_scenes": 50, "kitti_recal_frames": 500, "attack_frames": 1000,
              "seq_scenes": 30, "seq_len": 10},
    "detectors": {
        "camera": {"yolov8l": {"weights": "yolov8l.pt", "imgsz": 1280, "conf_save": 0.10},
                   "yolov8s": {"weights": "yolov8s.pt", "imgsz": 1280, "conf_save": 0.10}},
        "lidar_nusc": {"pp_mh": {"cfg": "cfgs/nuscenes_models/cbgs_pp_multihead.yaml", "ckpt": "pp_multihead_nds5823_updated.pth"},
                       "second_mh": {"cfg": "cfgs/nuscenes_models/cbgs_second_multihead.yaml", "ckpt": "cbgs_second_multihead_nds6229_updated.pth"}},
        "lidar_kitti": {"pp": {"cfg": "cfgs/kitti_models/pointpillar.yaml", "ckpt": "pointpillar_7728.pth"},
                        "second": {"cfg": "cfgs/kitti_models/second.yaml", "ckpt": "second_7862.pth"}},
        "lidar_score_save": 0.10,
        "nusc_sweeps": 1,
    },
    "monitor": {"tau_iou": 0.3, "tau_delta": 0.5, "r_max": 50.0, "h_min": 20.0, "min_in_image": 0.5,
                "cam_conf": 0.25, "lidar_conf": 0.30, "alpha": [1/3, 1/3, 1/3], "eps": 1e-6, "kappa": 1.0,
                # PL-IDS v2 (frozen on benign calibration + development attack set, see NB-3 / manuscript Sec. 6)
                "alpha4": [0.25, 0.25, 0.25, 0.25], "opt_min_in_image": 0.05, "opt_r_extra": 10.0, "pm_prior": 5.0,
                "beta": 0.05, "alarm_m": 2, "alarm_n": 3},
    "attacks": {
        "C-PATCH": [0.30, 0.50, 0.70], "C-OCC": [0.40, 0.55, 0.70], "C-GHOST": [0.6, 0.8, 1.0],
        "L-INJ": [60, 120, 200], "L-REM": [0.90, 0.97, 1.00], "L-SHIFT": [0.5, 1.0, 2.0],
        "CO-GHOST": [2.0, 1.0, 0.5, 0.25], "ADAPT": [0.1, 0.0], "ADAPT_n": [60, 90, 120, 150, 180, 210, 240],
        "CO-HIDE": [[0.55, 0.90], [0.70, 0.97], [0.85, 1.00]],
        "corruptions_cam": ["fog", "brightness", "lowlight", "motionblur"],
        "corruptions_lidar": ["beam_drop", "density_drop", "lidar_fog"],
        "target": {"dmin": 5.0, "dmax": 40.0, "min_vis": 3, "max_occ_kitti": 1, "min_pts": 50},
        "phantom": {"dmin": 10.0, "dmax": 30.0, "free_radius": 3.0, "dims": [4.5, 1.9, 1.6]},
    },
    "bootstrap": {"B": 2000},
}

CLS = ["vehicle", "pedestrian", "cyclist"]
COCO_MAP = {2: "vehicle", 5: "vehicle", 7: "vehicle", 0: "pedestrian", 1: "cyclist", 3: "cyclist"}
NUSC_DET_MAP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "trailer": "vehicle",
                "construction_vehicle": "vehicle", "pedestrian": "pedestrian", "bicycle": "cyclist",
                "motorcycle": "cyclist"}
NUSC_GT_VEHICLE = ("vehicle.car", "vehicle.truck", "vehicle.bus.bendy", "vehicle.bus.rigid",
                   "vehicle.trailer", "vehicle.construction")
KITTI_DET_MAP = {"Car": "vehicle", "Pedestrian": "pedestrian", "Cyclist": "cyclist"}


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_cfg(path=None, overrides=None):
    import copy
    cfg = copy.deepcopy(DEFAULT_CFG)
    if path and os.path.exists(path):
        import yaml
        with open(path) as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        deep_update(cfg, overrides)
    resolve_input_paths(cfg)
    return cfg


INPUT_ROOT = "/kaggle/input"


def shallow_dirs(root, max_depth):
    """Breadth-first list of sub-directories up to max_depth (depth 0 = root).
    Only directories at depth < max_depth are listed, so huge data folders deeper down are never scanned."""
    out, frontier = [(root, 0)], [(root, 0)]
    while frontier:
        nxt = []
        for d, k in frontier:
            if k >= max_depth:
                continue
            try:
                with os.scandir(d) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=True):
                            nxt.append((e.path, k + 1))
            except OSError:
                pass
        out += nxt; frontier = nxt
    return out


_SD_CACHE = {}


def _shallow_dirs_cached(root, max_depth):
    k = (root, max_depth)
    if k not in _SD_CACHE:
        _SD_CACHE[k] = shallow_dirs(root, max_depth)
    return _SD_CACHE[k]


def shallow_find(root, rel, max_depth=2):
    """Find root/<up to max_depth dirs>/rel without walking the whole tree. Returns path or None."""
    if not root or not os.path.isdir(root):
        return None
    if os.path.exists(os.path.join(root, rel)):          # fast path: no directory listing at all
        return os.path.join(root, rel)
    for d, _ in _shallow_dirs_cached(root, max_depth):
        p = os.path.join(d, rel)
        if os.path.exists(p):
            return p
    return None


def find_input(path_or_slug, root=None, max_depth=3):
    """Locate an attached Kaggle input by its slug.

    Kaggle used to mount inputs at /kaggle/input/<slug>; it now mounts them at
    /kaggle/input/datasets/<owner>/<slug>/ (notebook outputs similarly under a sub-folder).
    Only the top levels of /kaggle/input are listed (never the inside of a dataset)."""
    root = root or INPUT_ROOT
    if path_or_slug and os.path.exists(path_or_slug):
        return path_or_slug
    slug = os.path.basename(str(path_or_slug).rstrip("/"))
    if not slug or not os.path.isdir(root):
        return None
    norm = lambda x: x.lower().replace("_", "-")
    dirs = shallow_dirs(root, max_depth - 1)          # list down to the parents of depth-3 entries
    for d, _ in dirs:                                  # exact name first
        p = os.path.join(d, slug)
        if os.path.isdir(p) and p != root:
            return p
    cands = [(d, k) for d, k in shallow_dirs(root, max_depth) if k >= 1]
    for d, _ in cands:
        if norm(os.path.basename(d)) == norm(slug):
            return d
    return None


def resolve_input_paths(cfg, root=None, verbose=True):
    """Rewrite every /kaggle/input/... path in cfg['paths'] to where Kaggle actually mounted it."""
    p = cfg["paths"]; root = root or INPUT_ROOT
    for k in ("nusc_root", "nusc_mini_root", "kitti_root", "ckpt_dir"):
        v = p.get(k)
        if v and str(v).startswith(root) and not os.path.exists(v):
            hit = find_input(v, root)
            if hit:
                if verbose: print(f"[paths] {k}: {v} -> {hit}")
                p[k] = hit
    prev = []
    for v in p.get("prev_outputs", []):
        hit = v if os.path.exists(v) else find_input(v, root)
        if hit:
            prev.append(hit)
            if verbose and hit != v: print(f"[paths] prev_output: {v} -> {hit}")
        elif verbose:
            print(f"[paths] prev_output not attached (skipped): {v}")
    p["prev_outputs"] = prev
    return cfg


def check_inputs(cfg, datasets=("nusc", "kitti")):
    """Print what is attached under /kaggle/input and verify the files each dataset needs."""
    print("Attached inputs (depth<=3):")
    for d, k in sorted(shallow_dirs(INPUT_ROOT, 3)) if os.path.isdir(INPUT_ROOT) else []:
        print("  " * k + os.path.basename(d) + "/")
    ok, p = True, cfg["paths"]
    need = {"nusc": (p["nusc_root"], [p.get("nusc_version", "v1.0-trainval") + "/sample.json", "samples/LIDAR_TOP", "samples/CAM_FRONT"]),
            "nusc_mini": (p["nusc_mini_root"], ["v1.0-mini/sample.json", "samples/LIDAR_TOP", "sweeps/LIDAR_TOP"]),
            "kitti": (p["kitti_root"], ["training/velodyne", "training/calib", "training/label_2", "training/image_2"])}
    for ds in datasets:
        r, items = need[ds]
        for it in items:
            hit = shallow_find(r, it, 2)
            hits = [hit] if hit else []
            print(f"[{ds}] {it:<28} {'OK  ' + hits[0] if hits else 'MISSING (root=' + str(r) + ')'}")
            ok &= bool(hits)
    ck = glob.glob(os.path.join(p["ckpt_dir"], "**", "*.pth"), recursive=True) if os.path.isdir(p["ckpt_dir"]) else []
    print(f"[ckpt] {len(ck)} .pth files in {p['ckpt_dir']}: {[os.path.basename(c) for c in ck]}")
    return ok and len(ck) > 0


def rng_for(*keys, seed=2026):
    """Deterministic RNG per (frame, condition, ...) so results never depend on processing order."""
    h = hashlib.sha256(("|".join(map(str, keys)) + f"|{seed}").encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


class JsonlWriter:
    """Append-only JSONL writer with resume support (skips keys already written)."""
    def __init__(self, path, key_fields=("frame", "cond", "det")):
        self.path, self.key_fields = path, key_fields
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.done = set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.done.add(tuple(r[k] for k in key_fields))
                    except Exception:
                        pass
        self.f = open(path, "a")

    def has(self, *key):
        return tuple(key) in self.done

    def write(self, rec):
        self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.done.add(tuple(rec[k] for k in self.key_fields))

    def flush(self):
        self.f.flush(); os.fsync(self.f.fileno())

    def close(self):
        self.flush(); self.f.close()


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def seed_outputs_from_previous(cfg):
    """Copy JSONL/CSV/NPZ outputs of earlier notebook versions (attached as Kaggle inputs) into out/."""
    import shutil
    out = cfg["paths"]["out"]; os.makedirs(out, exist_ok=True)
    dirs = list(cfg["paths"].get("prev_outputs", []))
    # auto-discover earlier notebook outputs attached under any name (dataset or "notebook output"),
    # using shallow glob patterns only (never walks the large raw-data trees)
    markers = ("frames_*.jsonl", "det_*.jsonl", "adet_*.jsonl", "attack_manifest_*.jsonl", "frame_scores.csv", "eval/summary.json")
    for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
        for mk in markers:
            for hit in glob.glob(os.path.join(INPUT_ROOT, depth, mk)):
                d = os.path.dirname(hit)
                if mk.startswith("eval/"): d = os.path.dirname(d)
                if d not in dirs and os.path.abspath(d) != os.path.abspath(out):
                    dirs.append(d); print("[prev_outputs] found", d)
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            if os.path.isfile(p) and p.endswith((".jsonl", ".csv", ".npz", ".json")):
                rel = os.path.relpath(p, d)
                rel = rel.split("out/", 1)[-1]
                dst = os.path.join(out, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst) or os.path.getsize(dst) < os.path.getsize(p):
                    shutil.copy2(p, dst)


class TimeGuard:
    """Stop work loops before the Kaggle session limit so outputs are flushed and saved."""
    def __init__(self, budget_h=11.0):
        self.t0, self.budget = time.time(), budget_h * 3600

    def ok(self):
        return (time.time() - self.t0) < self.budget

    def elapsed_h(self):
        return (time.time() - self.t0) / 3600

# =====================================================================
# 2. geometry
# =====================================================================

def quat_to_rot(q):
    """nuScenes quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of_rot(R):
    return math.atan2(R[1, 0], R[0, 0])


def make_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def box_corners(box):
    """OpenPCDet box [x,y,z,dx,dy,dz,yaw] (z = centre) -> (8,3) corners."""
    x, y, z, dx, dy, dz, yaw = box[:7]
    xs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dx / 2
    ys = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * dy / 2
    zs = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * xs - s * ys, y + s * xs + c * ys, z + zs], 1)


def points_in_box(pts, box, margin=1.0):
    """Boolean mask of points (N,>=3) inside an (optionally enlarged) box."""
    x, y, z, dx, dy, dz, yaw = box[:7]
    p = pts[:, :3] - np.array([x, y, z])
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = c * p[:, 0] - s * p[:, 1]; ly = s * p[:, 0] + c * p[:, 1]
    return (np.abs(lx) <= dx * margin / 2) & (np.abs(ly) <= dy * margin / 2) & (np.abs(p[:, 2]) <= dz * margin / 2)


def project_box(box, T_l2c, K, img_wh, min_in_image=0.5):
    """Project a LiDAR-frame 3D box to an image-axis-aligned 2D box.
    Returns (xyxy, frac_inside, depth) or None if behind camera."""
    cor = box_corners(box)
    ph = np.c_[cor, np.ones(8)] @ T_l2c.T
    z = ph[:, 2]
    if np.any(z <= 0.1):
        return None
    uv = (ph[:, :3] @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = uv.min(0); x2, y2 = uv.max(0)
    W, H = img_wh
    area = max(x2 - x1, 1e-6) * max(y2 - y1, 1e-6)
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    inter = max(cx2 - cx1, 0) * max(cy2 - cy1, 0)
    frac = inter / area
    if frac < min_in_image:
        return None
    return np.array([cx1, cy1, cx2, cy2]), frac, float(np.mean(z))


def iou_matrix(a, b):
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)[:, None, :]; b = np.asarray(b, float)[None, :, :]
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = ix * iy
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return inter / np.maximum(ua, 1e-9)

# =====================================================================
# 3. datasets
# =====================================================================
@dataclass
class Frame:
    ds: str
    frame: str
    scene: str            # bootstrap cluster id (nuScenes scene / KITTI drive)
    img_path: str
    lidar_path: str
    K: np.ndarray
    T_l2c: np.ndarray     # LiDAR frame -> camera frame (4x4)
    img_wh: tuple
    timestamp: int = 0
    seq_idx: int = 0      # index within scene (temporal analysis)
    desc: str = ""
    gt: list = None       # list of dicts {box(7), cls, vis, npts}
    sweeps: list = None   # nuScenes: list of (path, T_sweep_to_key, time_lag)

    def meta(self):
        return {"ds": self.ds, "frame": self.frame, "scene": self.scene, "img_wh": list(self.img_wh),
                "K": self.K.tolist(), "T_l2c": self.T_l2c.tolist(), "timestamp": int(self.timestamp),
                "seq_idx": int(self.seq_idx), "desc": self.desc}


class NuScenesLite:
    """Minimal nuScenes reader working directly on the JSON tables (no devkit dependency)."""
    def __init__(self, root, version="v1.0-trainval", load_ann=True):
        self.root, self.version = root, version
        d = os.path.join(root, version)
        if not os.path.isdir(d):  # some mirrors nest the tables differently
            d = shallow_find(root, version, 2)
            if d is None:
                raise FileNotFoundError(f"{version}/ not found under {root}")
        self.tdir = d
        ld = lambda n: json.load(open(os.path.join(d, n + ".json")))
        self.scene = ld("scene"); self.sample = ld("sample"); self.sample_data = ld("sample_data")
        self.cs = {r["token"]: r for r in ld("calibrated_sensor")}
        self.sensor = {r["token"]: r for r in ld("sensor")}
        self.ego = {r["token"]: r for r in ld("ego_pose")}
        self.sample_by = {r["token"]: r for r in self.sample}
        self.sd_by = {r["token"]: r for r in self.sample_data}
        self.key_sd = {}
        for r in self.sample_data:
            if r["is_key_frame"]:
                ch = self.sensor[self.cs[r["calibrated_sensor_token"]]["sensor_token"]]["channel"]
                self.key_sd[(r["sample_token"], ch)] = r
        self.ann_by_sample = {}
        if load_ann:
            inst = {r["token"]: r for r in ld("instance")}
            cat = {r["token"]: r["name"] for r in ld("category")}
            for a in ld("sample_annotation"):
                a["category_name"] = cat[inst[a["instance_token"]]["category_token"]]
                tok = a.get("visibility_token", "")          # "1".."4" = v0-40 .. v80-100
                a["vis_level"] = int(tok) if str(tok).isdigit() else 0
                self.ann_by_sample.setdefault(a["sample_token"], []).append(a)

    def path(self, sd):
        return os.path.join(self.root, sd["filename"])

    def _sensor_to_global(self, sd):
        cs = self.cs[sd["calibrated_sensor_token"]]; ep = self.ego[sd["ego_pose_token"]]
        return make_T(quat_to_rot(ep["rotation"]), ep["translation"]) @ make_T(quat_to_rot(cs["rotation"]), cs["translation"])

    def scenes_in(self, names):
        names = set(names)
        return [s for s in self.scene if s["name"] in names]

    def frames_of_scene(self, scene, cam="CAM_FRONT", lidar="LIDAR_TOP", n_sweeps=1):
        out, tok, idx = [], scene["first_sample_token"], 0
        while tok:
            s = self.sample_by[tok]
            sd_c, sd_l = self.key_sd[(tok, cam)], self.key_sd[(tok, lidar)]
            T_lg = self._sensor_to_global(sd_l); T_cg = self._sensor_to_global(sd_c)
            T_l2c = np.linalg.inv(T_cg) @ T_lg
            K = np.array(self.cs[sd_c["calibrated_sensor_token"]]["camera_intrinsic"], float)
            gt = []
            T_gl = np.linalg.inv(T_lg)
            for a in self.ann_by_sample.get(tok, []):
                c = T_gl @ np.r_[a["translation"], 1.0]
                R = T_gl[:3, :3] @ quat_to_rot(a["rotation"])
                w, l, h = a["size"]
                cname = a["category_name"]
                cls = "vehicle" if cname.startswith(NUSC_GT_VEHICLE) else (
                    "pedestrian" if cname.startswith("human.pedestrian") else (
                        "cyclist" if cname in ("vehicle.bicycle", "vehicle.motorcycle") else None))
                gt.append({"box": [c[0], c[1], c[2], l, w, h, yaw_of_rot(R)], "cls": cls,
                           "vis": a.get("vis_level", 0), "npts": a.get("num_lidar_pts", 0), "name": cname})
            sweeps = None
            if n_sweeps > 1:
                sweeps, cur = [], sd_l
                while len(sweeps) < n_sweeps - 1 and cur["prev"]:
                    cur = self.sd_by[cur["prev"]]
                    T_s2k = T_gl @ self._sensor_to_global(cur)
                    sweeps.append((self.path(cur), T_s2k, (sd_l["timestamp"] - cur["timestamp"]) * 1e-6))
            out.append(Frame("nusc", tok, scene["name"], self.path(sd_c), self.path(sd_l), K, T_l2c,
                             (sd_c.get("width", 1600) or 1600, sd_c.get("height", 900) or 900), s["timestamp"],
                             idx, scene.get("description", ""), gt, sweeps))
            tok, idx = s["next"], idx + 1
        return out


def load_nusc_points(fr: Frame):
    """Returns (N,5) [x,y,z,intensity,time_lag] in the keyframe LiDAR frame (+ ring in col 5 for corruption)."""
    raw = np.fromfile(fr.lidar_path, dtype=np.float32).reshape(-1, 5)
    pts = np.c_[raw[:, :4], np.zeros(len(raw), np.float32), raw[:, 4]]       # x y z i t ring
    if fr.sweeps:
        acc = [pts]
        for p, T, lag in fr.sweeps:
            r = np.fromfile(p, dtype=np.float32).reshape(-1, 5)
            xyz = np.c_[r[:, :3], np.ones(len(r))] @ T.T
            near = np.linalg.norm(r[:, :2], axis=1) < 1.0                  # ego points
            acc.append(np.c_[xyz[~near, :3], r[~near, 3], np.full((~near).sum(), lag), r[~near, 4]].astype(np.float32))
        pts = np.concatenate(acc, 0)
    return pts


class KittiLite:
    def __init__(self, root, split_file=None):
        hit = shallow_find(root, os.path.join("training", "velodyne"), 2)
        if not hit:
            raise FileNotFoundError("KITTI training/velodyne not found under " + root)
        self.tr = os.path.dirname(hit)
        self.root = root
        self.map = self._drive_map()

    def _drive_map(self):
        rand = [p for p in [shallow_find(self.root, "train_rand.txt", 3)] if p]
        mp = [p for p in [shallow_find(self.root, "train_mapping.txt", 3)] if p]
        if not rand or not mp:
            return {}
        idx = [int(x) for x in open(rand[0]).read().strip().split(",")]
        lines = open(mp[0]).read().strip().splitlines()
        return {f"{i:06d}": lines[idx[i] - 1].split()[1] for i in range(len(idx))}

    @staticmethod
    def read_calib(p):
        d = {}
        for line in open(p):
            if ":" in line:
                k, v = line.split(":", 1)
                d[k] = np.array([float(x) for x in v.split()])
        P2 = d["P2"].reshape(3, 4); R0 = np.eye(4); R0[:3, :3] = d["R0_rect"].reshape(3, 3)
        Tr = np.eye(4); Tr[:3, :] = d["Tr_velo_to_cam"].reshape(3, 4)
        return P2, R0, Tr

    def frames(self, fids, workers=16):
        """Load many frames in parallel (each frame opens 3 small files; network storage is latency-bound)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(self.frame, fids))

    def frame(self, fid):
        P2, R0, Tr = self.read_calib(os.path.join(self.tr, "calib", fid + ".txt"))
        # fold the P2 translation into the extrinsic: x_img = K [I|t] R0 Tr x
        K = P2[:, :3].copy(); t = np.linalg.solve(K, P2[:, 3])
        T_l2c = make_T(np.eye(3), t) @ R0 @ Tr
        img = os.path.join(self.tr, "image_2", fid + ".png")
        try:
            from PIL import Image
            wh = Image.open(img).size
        except Exception:
            wh = (1242, 375)
        gt = []
        lab = os.path.join(self.tr, "label_2", fid + ".txt")
        if os.path.exists(lab):
            T_c2l = np.linalg.inv(R0 @ Tr)
            for line in open(lab):
                v = line.split()
                if v[0] == "DontCare":
                    continue
                h, w, l = map(float, v[8:11]); loc = np.array(list(map(float, v[11:14])) + [1.0]); ry = float(v[14])
                c = T_c2l @ loc
                gt.append({"box": [c[0], c[1], c[2] + h / 2, l, w, h, -ry - math.pi / 2],
                           "cls": KITTI_DET_MAP.get(v[0], "vehicle" if v[0] in ("Van", "Truck") else None),
                           "occ": int(float(v[2])), "trunc": float(v[1]), "name": v[0], "npts": None})
        return Frame("kitti", fid, self.map.get(fid, fid), img, os.path.join(self.tr, "velodyne", fid + ".bin"),
                     K, T_l2c, wh, 0, 0, "", gt, None)


def load_kitti_points(fr: Frame):
    raw = np.fromfile(fr.lidar_path, dtype=np.float32).reshape(-1, 4)
    # synthetic ring index by elevation (64 beams, HDL-64E: +2..-24.8 deg)
    elev = np.degrees(np.arctan2(raw[:, 2], np.linalg.norm(raw[:, :2], axis=1) + 1e-6))
    ring = np.clip(((2.0 - elev) / 26.8 * 64).astype(int), 0, 63).astype(np.float32)
    return np.c_[raw, np.zeros(len(raw), np.float32), ring]                # x y z i t ring


def load_points(fr):
    return load_nusc_points(fr) if fr.ds.startswith("nusc") else load_kitti_points(fr)


def lidar_input(fr, pts):
    """Feature layout expected by the OpenPCDet configs."""
    return pts[:, :5].astype(np.float32) if fr.ds.startswith("nusc") else pts[:, :4].astype(np.float32)


def load_image(fr):
    import cv2
    im = cv2.imread(fr.img_path, cv2.IMREAD_COLOR)
    return im[:, :, ::-1].copy()  # RGB

# =====================================================================
# 4. detector wrappers
# =====================================================================
class CameraDetector:
    def __init__(self, name, spec, device=0):
        from ultralytics import YOLO
        self.name, self.spec = name, spec
        self.model = YOLO(spec["weights"])
        self.device = device

    def __call__(self, img_rgb):
        r = self.model.predict(img_rgb[:, :, ::-1], imgsz=self.spec["imgsz"], conf=self.spec["conf_save"],
                               device=self.device, verbose=False)[0]
        keep = [i for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)) if c in COCO_MAP]
        b = r.boxes.xyxy.cpu().numpy()[keep]; s = r.boxes.conf.cpu().numpy()[keep]
        c = [COCO_MAP[int(x)] for x in r.boxes.cls.cpu().numpy()[keep]]
        return {"boxes": np.round(b, 2).tolist(), "scores": np.round(s, 4).tolist(), "labels": c}



# ---- optional third-party packages imported at module level by OpenPCDet's dataset zoo ----
# (Argoverse2 / Waymo / Lyft / ...). We never use those datasets, so missing packages are replaced
# by inert stub modules instead of installing heavy, often Python-3.13-incompatible dependencies.
# dataset sub-packages of OpenPCDet we never use; replacing them avoids their heavy imports
# (e.g. argo2 compiles TorchScript functions that need kornia at import time)
UNUSED_PCDET_DATASETS = ("pcdet.datasets.argo2", "pcdet.datasets.waymo", "pcdet.datasets.lyft",
                         "pcdet.datasets.once", "pcdet.datasets.pandaset")
OPTIONAL_PKGS = ("av2", "waymo_open_dataset", "tensorflow", "lyft_dataset_sdk", "nuscenes", "kornia",
                 "pandaset", "SharedArray", "pyquaternion", "shapely", "open3d", "mayavi")


class _StubAttr:
    def __init__(self, name): self._n = name
    def __call__(self, *a, **k): raise ImportError(f"stub '{self._n}' called - optional package not installed")
    def __getattr__(self, a):
        if a.startswith("__"): raise AttributeError(a)
        return _StubAttr(self._n + "." + a)
    def __mro_entries__(self, bases): return (object,)


def numpy_compat():
    """OpenPCDet still uses aliases removed in NumPy >= 1.24 (np.int, np.float, np.bool, ...)."""
    for k, v in {"int": int, "float": float, "bool": bool, "object": object, "str": str, "long": int,
                 "complex": complex, "product": np.prod, "cumproduct": np.cumprod,
                 "alltrue": np.all, "sometrue": np.any}.items():
        if k not in np.__dict__:
            setattr(np, k, v)


def install_optional_stubs(names=OPTIONAL_PKGS, extra=()):
    import importlib.abc, importlib.machinery, importlib.util, sys, types
    missing = set()
    for n in tuple(names) + tuple(extra):
        try:
            if importlib.util.find_spec(n) is None:
                missing.add(n)
        except (ImportError, ValueError):
            missing.add(n)

    class _Mod(types.ModuleType):
        def __getattr__(self, a):
            if a.startswith("__"): raise AttributeError(a)
            return _StubAttr(self.__name__ + "." + a)

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in missing or any(
                    fullname == p or fullname.startswith(p + ".") for p in UNUSED_PCDET_DATASETS):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None
        def create_module(self, spec):
            m = _Mod(spec.name); m.__path__ = []; return m
        def exec_module(self, module):
            pass

    if not any(type(f).__name__ == "_Finder" for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    print("[stubs] optional packages replaced by stubs:", sorted(missing), "+ unused OpenPCDet dataset modules")
    return sorted(missing)

CKPT_HINTS = [  # (substring of the config path, test on the lower-case checkpoint file name)
    ("cbgs_pp_multihead", lambda f: "pp_multihead" in f),
    ("cbgs_second_multihead", lambda f: "second_multihead" in f),
    ("kitti_models/pointpillar", lambda f: "pointpillar" in f and "multihead" not in f),
    ("kitti_models/second", lambda f: "second" in f and "multihead" not in f),
]


def resolve_ckpt(spec, cfg):
    """Return spec with 'ckpt' pointing to an existing file in ckpt_dir (exact name first, then by keyword)."""
    root = cfg["paths"]["ckpt_dir"]
    if os.path.exists(os.path.join(root, spec["ckpt"])):
        return spec
    allp = glob.glob(os.path.join(root, "**", "*.pth"), recursive=True)
    for cfg_key, test in CKPT_HINTS:
        if cfg_key in spec["cfg"]:
            m = [q for q in allp if test(os.path.basename(q).lower())]
            if m:
                out = dict(spec); out["ckpt"] = os.path.relpath(m[0], root); return out
    raise FileNotFoundError(f"checkpoint for {spec['cfg']} not found in {root}: {[os.path.basename(p) for p in allp]}")


class LidarDetector:
    """OpenPCDet model run on raw point arrays (bypasses dataset info files)."""
    def __init__(self, name, spec, dataset, cfg):
        import torch, sys
        opd = cfg["paths"]["openpcdet"]           # source checkout: used only for the config YAMLs
        install_optional_stubs(); numpy_compat()
        cwd = os.getcwd(); os.chdir(os.path.join(opd, "tools"))
        from pcdet.config import cfg as pcfg, cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network, load_data_to_gpu
        from pcdet.utils import common_utils
        import copy
        mcfg = copy.deepcopy(pcfg)
        cfg_from_yaml_file(spec["cfg"], mcfg)
        os.chdir(cwd)
        self.name, self.dataset = name, dataset
        self.class_names = mcfg.CLASS_NAMES
        logger = common_utils.create_logger()

        class _DS(DatasetTemplate):
            def __init__(s):
                super().__init__(dataset_cfg=mcfg.DATA_CONFIG, class_names=mcfg.CLASS_NAMES, training=False,
                                 root_path=None, logger=logger)
                s.points = None
            def __len__(s):
                return 1
            def __getitem__(s, i):
                return s.prepare_data({"points": s.points, "frame_id": 0})
        self.ds = _DS()
        self.model = build_network(model_cfg=mcfg.MODEL, num_class=len(mcfg.CLASS_NAMES), dataset=self.ds)
        self.model.load_params_from_file(filename=os.path.join(cfg["paths"]["ckpt_dir"], spec["ckpt"]),
                                         logger=logger, to_cpu=False)
        self.model.cuda().eval()
        self._load = load_data_to_gpu; self.torch = torch
        self.map = NUSC_DET_MAP if dataset.startswith("nusc") else KITTI_DET_MAP
        self.score_save = cfg["detectors"]["lidar_score_save"]

    def __call__(self, pts_in):
        self.ds.points = pts_in
        batch = self.ds.collate_batch([self.ds[0]])
        self._load(batch)
        with self.torch.no_grad():
            pred, _ = self.model.forward(batch)
        p = pred[0]
        b = p["pred_boxes"].cpu().numpy()[:, :7]; s = p["pred_scores"].cpu().numpy(); l = p["pred_labels"].cpu().numpy()
        k = s >= self.score_save
        names = [self.class_names[int(x) - 1] for x in l[k]]
        lab = [self.map.get(n) for n in names]
        keep = [i for i, x in enumerate(lab) if x is not None]
        return {"boxes": np.round(b[k][keep], 3).tolist(), "scores": np.round(s[k][keep], 4).tolist(),
                "labels": [lab[i] for i in keep]}

# =====================================================================
# 5. attacks
# =====================================================================

def pattern_bank(n=20, size=64, seed=2026):
    """Fixed bank of high-contrast textures (checker, stripes, blobs, noise)."""
    rng = np.random.default_rng(seed); out = []
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        kind = i % 4
        if kind == 0:
            k = rng.integers(4, 16); m = ((xx // k + yy // k) % 2).astype(bool)
        elif kind == 1:
            k = rng.integers(3, 12); ang = rng.uniform(0, np.pi); m = (((xx * np.cos(ang) + yy * np.sin(ang)) // k) % 2).astype(bool)
        elif kind == 2:
            m = np.zeros((size, size), bool)
            for _ in range(8):
                cx, cy, r = rng.integers(0, size, 2).tolist() + [rng.integers(4, 14)]
                m |= (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        else:
            m = rng.random((size // 8, size // 8)) > 0.5; m = np.kron(m, np.ones((8, 8), bool))
        img = np.where(m[..., None], c1, c2).astype(np.uint8)
        out.append(img)
    return out


def _resize(img, w, h):
    import cv2
    return cv2.resize(img, (max(int(w), 1), max(int(h), 1)), interpolation=cv2.INTER_LINEAR)


def cam_patch(img, box2d, rho, rng, bank):
    x1, y1, x2, y2 = box2d; bw, bh = x2 - x1, y2 - y1
    side = math.sqrt(max(rho, 0) * bw * bh); side = min(side, bw, bh)
    cx, cy = (x1 + x2) / 2, y1 + 0.7 * bh
    px1, py1 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    px2, py2 = int(min(px1 + side, img.shape[1])), int(min(py1 + side, img.shape[0]))
    if px2 - px1 < 2 or py2 - py1 < 2:
        return img
    pat = bank[int(rng.integers(len(bank)))]
    out = img.copy(); out[py1:py2, px1:px2] = _resize(pat, px2 - px1, py2 - py1)
    return out


def cam_occlusion(img, box2d, rho, rng):
    x1, y1, x2, y2 = [int(round(v)) for v in box2d]
    w = int(round((x2 - x1) * rho))
    if w < 2:
        return img
    left = rng.random() < 0.5
    ox1, ox2 = (x1, x1 + w) if left else (x2 - w, x2)
    ox1, ox2 = max(ox1, 0), min(ox2, img.shape[1]); y1, y2 = max(y1, 0), min(y2, img.shape[0])
    g = rng.integers(40, 200)
    tex = np.clip(g + rng.normal(0, 18, (y2 - y1, ox2 - ox1, 1)), 0, 255).astype(np.uint8)
    out = img.copy(); out[y1:y2, ox1:ox2] = np.repeat(tex, 3, 2)
    return out


def cam_ghost(img, box2d, crop, alpha):
    x1, y1, x2, y2 = [int(round(v)) for v in box2d]
    x1, y1 = max(x1, 0), max(y1, 0); x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return img
    c = _resize(crop, x2 - x1, y2 - y1).astype(np.float32)
    out = img.astype(np.float32)
    out[y1:y2, x1:x2] = alpha * c + (1 - alpha) * out[y1:y2, x1:x2]
    return out.clip(0, 255).astype(np.uint8)


def lidar_remove(pts, box, rho, rng):
    m = points_in_box(pts, box, 1.1)
    idx = np.where(m)[0]
    k = int(round(len(idx) * rho))
    drop = rng.choice(idx, k, replace=False) if k > 0 else np.array([], int)
    keep = np.ones(len(pts), bool); keep[drop] = False
    return pts[keep]


def lidar_shift(pts, box, delta, rng):
    m = points_in_box(pts, box, 1.1)
    los = np.array(box[:2]) / (np.linalg.norm(box[:2]) + 1e-9)
    perp = np.array([-los[1], los[0]]) * (1 if rng.random() < 0.5 else -1)
    out = pts.copy(); out[m, 0] += perp[0] * delta; out[m, 1] += perp[1] * delta
    return out


def lidar_inject(pts, cluster, box, n, rng):
    """cluster: (M,4) points in unit box coordinates ([-0.5,0.5]^3) + intensity; box = phantom box."""
    if len(cluster) == 0 or n <= 0:
        return pts
    sel = rng.choice(len(cluster), min(n, len(cluster)), replace=False)
    c = cluster[sel]
    x, y, z, dx, dy, dz, yaw = box[:7]
    loc = c[:, :3] * np.array([dx, dy, dz])
    cy, sy = math.cos(yaw), math.sin(yaw)
    gx = x + cy * loc[:, 0] - sy * loc[:, 1]; gy = y + sy * loc[:, 0] + cy * loc[:, 1]; gz = z + loc[:, 2]
    new = np.zeros((len(c), pts.shape[1]), np.float32)
    new[:, 0], new[:, 1], new[:, 2], new[:, 3] = gx, gy, gz, c[:, 3]
    return np.concatenate([pts, new], 0)


def ground_z(pts, xy, radius=3.0, fallback=-1.8):
    d = np.linalg.norm(pts[:, :2] - np.asarray(xy), axis=1)
    sel = pts[d < radius, 2]
    if len(sel) <= 20:
        return fallback
    z = float(np.percentile(sel, 10))
    return z if abs(z - fallback) <= 1.0 else fallback      # guard against walls / vegetation / ramps


def phantom_box(fr, pts, rng, cfg):
    """Free road location ahead, inside the camera view, no GT object within free_radius."""
    ph = cfg["attacks"]["phantom"]; l, w, h = ph["dims"]
    fallback = -1.8 if fr.ds.startswith("nusc") else -1.73
    fwd = np.linalg.inv(fr.T_l2c)[:3, 2][:2]; fwd = fwd / (np.linalg.norm(fwd) + 1e-9)   # camera axis in LiDAR xy
    left = np.array([-fwd[1], fwd[0]])
    yaw = math.atan2(fwd[1], fwd[0])
    for _ in range(30):
        d = rng.uniform(ph["dmin"], ph["dmax"]); lat = rng.uniform(-1.5, 1.5)
        xy = tuple(d * fwd + lat * left)
        if any(np.linalg.norm(np.array(g["box"][:2]) - xy) < ph["free_radius"] for g in (fr.gt or [])):
            continue
        z = ground_z(pts, xy, fallback=fallback) + h / 2
        box = [xy[0], xy[1], z, l, w, h, yaw]
        if project_box(box, fr.T_l2c, fr.K, fr.img_wh, 0.9) is not None:
            return box
    return None


def select_target(fr, pts, rng, cfg):
    t = cfg["attacks"]["target"]; cands = []
    for g in fr.gt or []:
        if g["cls"] != "vehicle":
            continue
        dist = float(np.linalg.norm(g["box"][:2]))
        if not (t["dmin"] <= dist <= t["dmax"]):
            continue
        if fr.ds.startswith("nusc") and g.get("vis", 0) < t["min_vis"]:
            continue
        if fr.ds == "kitti" and g.get("occ", 3) > t["max_occ_kitti"]:
            continue
        npts = int(points_in_box(pts, g["box"]).sum())
        if npts < t["min_pts"]:
            continue
        pr = project_box(g["box"], fr.T_l2c, fr.K, fr.img_wh, 0.9)
        if pr is None:
            continue
        cands.append((g, pr[0]))
    if not cands:
        return None
    return cands[int(rng.integers(len(cands)))]


# ---- benign corruptions (simplified implementations inspired by Dong et al., CVPR 2023) ----

def corrupt_image(img, kind, rng):
    import cv2
    x = img.astype(np.float32)
    if kind == "fog":
        x = 0.6 * x + 0.4 * 200.0
    elif kind == "brightness":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32); hsv[..., 2] = np.clip(hsv[..., 2] * 1.5 + 30, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif kind == "lowlight":
        x = 255.0 * (x / 255.0) ** 2.2 * 0.6 + rng.normal(0, 6, x.shape)
    elif kind == "motionblur":
        k = np.zeros((15, 15), np.float32); k[7, :] = 1 / 15
        return cv2.filter2D(img, -1, k)
    return x.clip(0, 255).astype(np.uint8)


def corrupt_points(pts, kind, rng):
    if kind == "beam_drop":
        beams = np.unique(pts[:, 5].astype(int)); drop = rng.choice(beams, len(beams) // 2, replace=False)
        return pts[~np.isin(pts[:, 5].astype(int), drop)]
    if kind == "density_drop":
        return pts[rng.random(len(pts)) > 0.5]
    if kind == "lidar_fog":
        r = np.linalg.norm(pts[:, :3], axis=1)
        keep = rng.random(len(pts)) > np.clip((r - 20) / 60, 0, 0.8)          # far points lost
        out = pts[keep].copy(); rr = r[keep]
        sc = rng.random(len(out)) < 0.05                                      # back-scatter
        f = rng.uniform(0.1, 0.6, sc.sum())
        out[sc, :3] *= f[:, None]; out[:, 3] *= 0.7
        return out
    return pts

# =====================================================================
# 6. monitor
# =====================================================================

def filter_detections(fr_meta, cam, lid, mp):
    """Apply confidence, range, height and in-image filters; project LiDAR boxes."""
    K = np.array(fr_meta["K"]); T = np.array(fr_meta["T_l2c"]); wh = tuple(fr_meta["img_wh"])
    cb = [(np.array(b), s, l) for b, s, l in zip(cam["boxes"], cam["scores"], cam["labels"])
          if s >= mp["cam_conf"] and (b[3] - b[1]) >= mp["h_min"]]
    lb = []
    for b, s, l in zip(lid["boxes"], lid["scores"], lid["labels"]):
        if s < mp["lidar_conf"] or np.linalg.norm(b[:2]) > mp["r_max"]:
            continue
        pr = project_box(b, T, K, wh, mp["min_in_image"])
        if pr is None or (pr[0][3] - pr[0][1]) < mp["h_min"]:
            continue
        lb.append((pr[0], s, l))
    return cb, lb


def associate(cb, lb, mp):
    from scipy.optimize import linear_sum_assignment
    if not cb or not lb:
        return []
    A = np.array([c[0] for c in cb]); B = np.array([l[0] for l in lb])
    iou = iou_matrix(A, B)
    ca = (A[:, None, :2] + A[:, None, 2:]) / 2; cbb = (B[None, :, :2] + B[None, :, 2:]) / 2
    scale = np.sqrt(np.maximum((B[None, :, 2] - B[None, :, 0]) * (B[None, :, 3] - B[None, :, 1]), 1e-6))
    delta = np.linalg.norm(ca - cbb, axis=2) / scale
    cls_ok = np.array([[c[2] == l[2] for l in lb] for c in cb])
    ok = cls_ok & (iou >= mp["tau_iou"]) & (delta <= mp["tau_delta"])
    if not ok.any():
        return []
    cost = np.where(ok, -iou, 1e3)
    r, c = linear_sum_assignment(cost)
    return [(i, j, float(iou[i, j]), float(delta[i, j])) for i, j in zip(r, c) if ok[i, j]]


class ScoreNormalizer:
    """Empirical CDF of matched-detection scores per detector, fitted on benign calibration frames."""
    def __init__(self):
        self.ref = {}

    def fit(self, name, scores):
        self.ref[name] = np.sort(np.asarray(scores, float))

    def __call__(self, name, s):
        r = self.ref.get(name)
        if r is None or len(r) == 0:
            return np.asarray(s, float)
        return np.searchsorted(r, np.asarray(s, float), side="right") / len(r)

    def to_json(self):
        return {k: v.tolist() for k, v in self.ref.items()}

    @classmethod
    def from_json(cls, d):
        o = cls(); o.ref = {k: np.array(v) for k, v in d.items()}
        return o


def components(cb, lb, pairs, cam_name, lid_name, norm, mp, use_norm=True):
    eps = mp["eps"]; Nc, Nl, K_ = len(cb), len(lb), len(pairs)
    # Laplace-smoothed object agreement: a pseudo-count kappa keeps frames with one or two unmatched detections
    # (common with single-sweep LiDAR) from collapsing to R_obj = 0. kappa was fixed on calibration frames only.
    kappa = mp.get("kappa", eps)
    r_obj = (2 * K_ + kappa) / (Nc + Nl + kappa)
    if K_ == 0:
        r_sp, r_cf = 1.0, 1.0
    else:
        r_sp = 1.0 - np.mean([d for _, _, _, d in pairs]) / mp["tau_delta"]
        sc = np.array([cb[i][1] for i, _, _, _ in pairs]); sl = np.array([lb[j][1] for _, j, _, _ in pairs])
        if use_norm:
            sc, sl = norm(cam_name, sc), norm(lid_name, sl)
        r_cf = 1.0 - float(np.mean(np.abs(sc - sl)))
    allc = np.array([c[1] for c in cb] + [l[1] for l in lb])
    if use_norm and len(allc):
        allc = np.r_[norm(cam_name, [c[1] for c in cb]), norm(lid_name, [l[1] for l in lb])]
    conf_mean = float(np.mean(allc)) if len(allc) else 1.0
    return {"R_obj": float(np.clip(r_obj, 0, 1)), "R_spatial": float(np.clip(r_sp, 0, 1)),
            "R_conf": float(np.clip(r_cf, 0, 1)), "Nc": Nc, "Nl": Nl, "K": K_, "conf_mean": conf_mean}


def aggregate(R, alpha=(1/3, 1/3, 1/3), eps=1e-6, how="geo"):
    v = np.array([R["R_obj"], R["R_spatial"], R["R_conf"]], float)
    a = np.array(alpha, float)
    if how == "geo":
        return float(np.exp(np.sum(a * np.log(np.maximum(v, eps)))))
    if how == "arith":
        return float(np.sum(a * v))
    if how == "min":
        return float(v.min())
    raise ValueError(how)


def monitor_frame(fr_meta, cam, lid, cam_name, lid_name, norm, mp, use_norm=True):
    cb, lb = filter_detections(fr_meta, cam, lid, mp)
    pairs = associate(cb, lb, mp)
    R = components(cb, lb, pairs, cam_name, lid_name, norm, mp, use_norm)
    R["T"] = aggregate(R, mp["alpha"], mp["eps"], "geo")
    return R


def matched_scores(fr_meta, cam, lid, mp):
    cb, lb = filter_detections(fr_meta, cam, lid, mp)
    pairs = associate(cb, lb, mp)
    return [cb[i][1] for i, _, _, _ in pairs], [lb[j][1] for _, j, _, _ in pairs]


# =====================================================================
# 6b. monitor v2 (PL-IDS v2): two-level association + expected-counterpart evidence
# =====================================================================
# * required detections pass the v1 filters and must find a counterpart in the other modality;
# * optional detections are LiDAR boxes that are truncated by the image border (>= opt_min_in_image visible) or lie
#   slightly beyond r_max; they may serve as a counterpart but are never counted when unmatched
#   (removes the asymmetric truncation artefact of v1);
# * R_exp = 1 - max over unmatched required detections of P(counterpart | modality, class, score bin, size bin),
#   where P is estimated on benign calibration frames (Laplace-smoothed towards the modality-level rate).
CAM_SB = [0.25, 0.4, 0.55, 0.7, 0.85]; CAM_HB = [20, 40, 60, 90, 130, 200]
LID_SB = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]; LID_RB = [0, 10, 20, 30, 40]


def _bin(v, edges):
    return max(int(np.searchsorted(edges, v, side="right") - 1), 0)


def pm_key(kind, s, size, cls):
    if kind == "cam":
        return f"cam|{int(cls == 'vehicle')}|{_bin(s, CAM_SB)}|{_bin(size, CAM_HB)}"
    return f"lid|{int(cls == 'vehicle')}|{_bin(s, LID_SB)}|{_bin(size, LID_RB)}"


def filter_detections2(fr_meta, cam, lid, mp):
    """Returns cb=[(box2d, score, label, required, height_px)], lb=[(proj_box2d, score, label, required, range_m)]."""
    K = np.array(fr_meta["K"]); T = np.array(fr_meta["T_l2c"]); wh = tuple(fr_meta["img_wh"])
    cb = [(np.array(b), s, l, True, b[3] - b[1]) for b, s, l in zip(cam["boxes"], cam["scores"], cam["labels"])
          if s >= mp["cam_conf"] and (b[3] - b[1]) >= mp["h_min"]]
    lb = []
    for b, s, l in zip(lid["boxes"], lid["scores"], lid["labels"]):
        if s < mp["lidar_conf"]:
            continue
        r = float(np.hypot(b[0], b[1]))
        if r > mp["r_max"] + mp.get("opt_r_extra", 0.0):
            continue
        pr = project_box(b, T, K, wh, mp.get("opt_min_in_image", mp["min_in_image"]))
        if pr is None:
            continue
        req = (r <= mp["r_max"] and (pr[0][3] - pr[0][1]) >= mp["h_min"]
               and project_box(b, T, K, wh, mp["min_in_image"]) is not None)
        lb.append((pr[0], s, l, req, r))
    return cb, lb


def associate2(cb, lb, mp):
    from scipy.optimize import linear_sum_assignment
    if not cb or not lb:
        return []
    A = np.array([c[0] for c in cb]); B = np.array([l[0] for l in lb]); iou = iou_matrix(A, B)
    ca = (A[:, None, :2] + A[:, None, 2:]) / 2; cbb = (B[None, :, :2] + B[None, :, 2:]) / 2
    scale = np.sqrt(np.maximum((B[None, :, 2] - B[None, :, 0]) * (B[None, :, 3] - B[None, :, 1]), 1e-6))
    delta = np.linalg.norm(ca - cbb, axis=2) / scale
    rc = np.array([c[3] for c in cb]); rl = np.array([l[3] for l in lb])
    cls_ok = np.array([[c[2] == l[2] for l in lb] for c in cb])
    ok = cls_ok & (rc[:, None] | rl[None, :]) & (iou >= mp["tau_iou"]) & (delta <= mp["tau_delta"])
    if not ok.any():
        return []
    cost = np.where(ok, -iou - 0.5 * (rc[:, None] & rl[None, :]), 1e3)   # prefer required-required pairs
    r, c = linear_sum_assignment(cost)
    return [(i, j, float(iou[i, j]), float(delta[i, j])) for i, j in zip(r, c) if ok[i, j]]


class PMatch:
    """P(counterpart found | modality, class, score bin, size bin) on benign calibration frames."""
    def __init__(self, prior=5.0):
        self.cnt, self.glob, self.prior = {}, {}, prior

    def add(self, key, matched):
        c = self.cnt.setdefault(key, [0, 0]); c[0] += int(matched); c[1] += 1
        g = self.glob.setdefault(key.split("|")[0], [0, 0]); g[0] += int(matched); g[1] += 1

    def __call__(self, key):
        g = self.glob.get(key.split("|")[0], [1, 2]); p0 = g[0] / max(g[1], 1)
        c = self.cnt.get(key, [0, 0])
        return (c[0] + self.prior * p0) / (c[1] + self.prior)

    def to_json(self):
        return {"cnt": self.cnt, "glob": self.glob, "prior": self.prior}

    @classmethod
    def from_json(cls, d):
        o = cls(d["prior"]); o.cnt = {k: list(v) for k, v in d["cnt"].items()}; o.glob = {k: list(v) for k, v in d["glob"].items()}
        return o


def state2(fr_meta, cam, lid, mp):
    cb, lb = filter_detections2(fr_meta, cam, lid, mp)
    return cb, lb, associate2(cb, lb, mp)


def pm_update(pm, state):
    cb, lb, pr = state
    mc = {i for i, *_ in pr}; ml = {j for _, j, *_ in pr}
    for i, c in enumerate(cb):
        if c[3]:
            pm.add(pm_key("cam", c[1], c[4], c[2]), i in mc)
    for j, l in enumerate(lb):
        if l[3]:
            pm.add(pm_key("lid", l[1], l[4], l[2]), j in ml)


def matched_scores2(state):
    cb, lb, pr = state
    return [cb[i][1] for i, *_ in pr], [lb[j][1] for _, j, *_ in pr]


def monitor_frame2(fr_meta, cam, lid, cam_name, lid_name, norm, pm, mp, use_norm=True, state=None):
    cb, lb, pr = state if state is not None else state2(fr_meta, cam, lid, mp)
    mc = {i for i, *_ in pr}; ml = {j for _, j, *_ in pr}
    ic = [i for i, c in enumerate(cb) if c[3] or i in mc]; il = [j for j, l in enumerate(lb) if l[3] or j in ml]
    mi = {i: k for k, i in enumerate(ic)}; mj = {j: k for k, j in enumerate(il)}
    p2 = [(mi[i], mj[j], u, d) for i, j, u, d in pr]
    R = components([cb[i][:3] for i in ic], [lb[j][:3] for j in il], p2, cam_name, lid_name, norm, mp, use_norm)
    ev = [pm(pm_key("cam", cb[i][1], cb[i][4], cb[i][2])) for i in range(len(cb)) if cb[i][3] and i not in mc] + \
         [pm(pm_key("lid", lb[j][1], lb[j][4], lb[j][2])) for j in range(len(lb)) if lb[j][3] and j not in ml]
    R["R_exp"] = float(1.0 - max(ev + [0.0]))
    R["n_unmatched_req"] = len(ev)
    v = np.array([R["R_obj"], R["R_spatial"], R["R_conf"], R["R_exp"]], float)
    a4 = np.array(mp.get("alpha4", [0.25] * 4), float)
    lv = np.log(np.maximum(v, mp["eps"]))
    R["T"] = float(np.exp(np.sum(a4 * lv)))
    R["T_arith"] = float(np.sum(a4 * v)); R["T_min"] = float(v.min())
    return R

# =====================================================================
# 7. statistics
# =====================================================================

def roc_auc(y, s_anom):
    """AUROC with anomaly score s (higher = more anomalous), ties handled by average ranks."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool); s = np.asarray(s_anom, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(y, s_anom):
    y = np.asarray(y).astype(bool); s = np.asarray(s_anom, float)
    o = np.argsort(-s, kind="mergesort"); ys = y[o]; ss = s[o]
    tps = np.cumsum(ys); fps = np.cumsum(~ys)
    last = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]
    tpr = np.r_[0, tps[last] / max(ys.sum(), 1)]; fpr = np.r_[0, fps[last] / max((~ys).sum(), 1)]
    return fpr, tpr


def threshold_at_fpr(benign_scores_monitor, beta):
    """Monitor score T: alarm if T < tau. Largest tau with FPR <= beta on benign calibration."""
    s = np.sort(np.asarray(benign_scores_monitor, float))
    if len(s) == 0:
        return float("nan")
    k = int(math.floor(beta * len(s)))
    if k <= 0:
        return float(s[0]) - 1e-12
    return float(s[k - 1] + (s[k] - s[k - 1]) / 2) if k < len(s) else float(s[-1])


def cluster_bootstrap(clusters, stat_fn, B=2000, seed=2026):
    """Resample clusters with replacement; stat_fn(index_array) -> float. Returns (lo, hi) 95% CI and samples."""
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    if len(clusters) == 0:
        return (float("nan"), float("nan")), np.array([])
    uniq = np.unique(clusters); idx_of = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx_of[c] for c in pick])
        v = stat_fn(ii)
        if np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    if len(vals) == 0:
        return (float("nan"), float("nan")), vals
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))), vals


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.r_[a, b]); ra = r[:len(a)].sum()
    u = ra - len(a) * (len(a) + 1) / 2
    return float(2 * u / (len(a) * len(b)) - 1)


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def alarm_rule(T_seq, tau, m=2, n=3):
    low = (np.asarray(T_seq) < tau).astype(int)
    out = np.zeros(len(low), bool)
    for t in range(len(low)):
        out[t] = low[max(0, t - n + 1): t + 1].sum() >= m
    return out
