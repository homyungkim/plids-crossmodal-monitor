#!/usr/bin/env python3
"""Recompute the main tables of the paper from the per-frame monitor scores (frame_scores.csv).

No GPU, no raw sensor data and no detectors are needed: frame_scores.csv (Zenodo data bundle, or the output of
notebooks/NB3_monitor_evaluation_CPU.ipynb) contains, for every (frame, condition, detector pair, protocol), the
PL-IDS v2 components and scores, the PL-IDS v1 baseline score and the attack-success flag.

Usage:
    python scripts/reproduce_tables.py --scores path/to/frame_scores.csv [--B 2000] [--out results/reproduced]

The script writes CSV files to --out and prints the key numbers next to the values reported in results/eval/.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xmodal_common as X  # noqa: E402

MP = X.DEFAULT_CFG["monitor"]
UNI = ("C-PATCH", "C-OCC", "C-GHOST", "L-INJ", "L-REM", "L-SHIFT")
METHODS = {"B0 confidence": "conf_mean", "B1 R_obj": "R_obj", "B2 R_spatial": "R_spatial", "B3 R_conf": "R_conf",
           "B8 R_exp": "R_exp", "B4 arithmetic": "T_arith", "B5 minimum": "T_min", "B6 Isolation Forest": "IF",
           "B7 PL-IDS v1 (frame-level)": "T_v1", "Proposed PL-IDS v2": "T"}


def load(path):
    S = pd.read_csv(path, dtype={"frame": str, "level": str, "scene": str}, low_memory=False)
    S["success"] = pd.to_numeric(S["success"], errors="coerce")
    return S


def paired(D, mask):
    pos = D[mask & (D.success == 1)]
    neg = D[(D.cond == "benign") & D.frame.isin(pos.frame.unique())]
    return pos, neg


def cell(pos, neg, col, B, tau=None, seed=2026):
    d = pd.concat([pos.assign(y=1), neg.assign(y=0)]); d = d[np.isfinite(d[col])]
    if len(pos) < 5 or d.y.nunique() < 2:
        return {"n_pos": len(pos), "AUROC": np.nan, "CI_lo": np.nan, "CI_hi": np.nan, "TPR@5%FPR_roc": np.nan, "TPR@tau": np.nan}
    y = d.y.values; s = -d[col].values; cl = d.scene.values
    auc = X.roc_auc(y, s)
    ci, _ = X.cluster_bootstrap(cl, lambda ii: X.roc_auc(y[ii], s[ii]), B=B, seed=seed) if B > 0 else ((np.nan, np.nan), None)
    t5 = np.nanpercentile(neg[col].values, 100 * MP["beta"])
    out = {"n_pos": len(pos), "AUROC": auc, "CI_lo": ci[0], "CI_hi": ci[1], "TPR@5%FPR_roc": float((pos[col] < t5).mean())}
    out["TPR@tau"] = float((pos[col] < tau).mean()) if tau is not None else np.nan
    return out


def per_condition(D, B, tau, label):
    rows = []
    for cond in sorted(c for c in D.cond.unique() if c != "benign" and not c.startswith("CORR-")):
        pos, neg = paired(D, D.cond == cond)
        r = cell(pos, neg, "T", B, tau); r1 = cell(pos, neg, "T_v1", 0)
        rows.append({"set": label, "condition": cond, "success_rate": float(D[D.cond == cond].success.mean()), **r, "AUROC_v1": r1["AUROC"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "reproduced"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = load(a.scores)
    main_ = S[(S.ds == "nusc") & (S.cam == "yolov8l") & (S.lid == "second_mh")]
    cal = main_[(main_.cond == "benign") & (main_.split == "cal")]
    tau = X.threshold_at_fpr(cal["T"].values, MP["beta"])
    test_b = main_[(main_.cond == "benign") & (main_.split == "test")]
    print(f"tau_T (nuScenes calibration, beta={MP['beta']}): {tau:.4f} | benign test FPR: {(test_b['T'] < tau).mean():.4f}")

    # Tables 11/12: per condition, nuScenes main pair
    T11 = per_condition(main_, a.B, tau, "nuScenes YOLOv8-L + SECOND-MH")
    T11.to_csv(os.path.join(a.out, "per_condition_nusc.csv"), index=False)
    # Table 15: per condition, KITTI benign-recalibrated protocol
    K = S[(S.ds == "kitti") & (S.cam == "yolov8l") & (S.lid == "second") & (S.proto == "recal")]
    tauk = X.threshold_at_fpr(K[(K.cond == "benign") & (K.split == "recal")]["T"].values, MP["beta"])
    TK = per_condition(K, a.B, tauk, "KITTI YOLOv8-L + SECOND (recal)")
    TK.to_csv(os.path.join(a.out, "per_condition_kitti_recal.csv"), index=False)

    # Table 13: baselines, pooled
    rows = []
    for scen, mask in [("unilateral", main_.family.isin(UNI)), ("CO-GHOST", main_.family == "CO-GHOST")]:
        pos, neg = paired(main_, mask)
        for m, col in METHODS.items():
            if col in main_:
                rows.append({"scenario": scen, "method": m, **cell(pos, neg, col, a.B)})
    T13 = pd.DataFrame(rows); T13.to_csv(os.path.join(a.out, "baselines.csv"), index=False)

    # Table 14: detector pairs and transfer
    rows = []
    for (ds, c, l, proto), D in S.groupby(["ds", "cam", "lid", "proto"]):
        pos, neg = paired(D, D.family.isin(UNI + ("CO-GHOST",)))
        rows.append({"dataset": ds, "pair": f"{c} + {l}", "protocol": proto, **cell(pos, neg, "T", a.B), "AUROC_v1": cell(pos, neg, "T_v1", 0)["AUROC"]})
    T14 = pd.DataFrame(rows); T14.to_csv(os.path.join(a.out, "transfer.csv"), index=False)

    # Temporal-rule sensitivity (nuScenes)
    seqA = main_[main_.family == "SEQ-CO-GHOST"]; ben = {sc: g.sort_values("seq_idx") for sc, g in test_b.groupby("scene")}
    rows = []
    for m, n in [(1, 1), (2, 3), (3, 3), (3, 5), (2, 5)]:
        al = sum(X.alarm_rule(g["T"].values, tau, m, n).sum() for g in ben.values()); rec = []
        for sc, g in seqA.groupby("scene"):
            if sc not in ben: continue
            s = ben[sc].set_index("frame")["T"].copy(); att = g.set_index("frame")["T"]; s.loc[att.index.intersection(s.index)] = att
            A = X.alarm_rule(s.values, tau, m, n); rec.append(A[s.index.isin(att.index)].mean())
        rows.append({"rule": f"{m}-of-{n}", "benign_alarm_rate": al / len(test_b), "benign_alarms_per_hour_2Hz": al / len(test_b) * 7200,
                     "attack_alarm_recall": float(np.mean(rec)) if rec else np.nan})
    TT = pd.DataFrame(rows); TT.to_csv(os.path.join(a.out, "temporal_rule_sensitivity.csv"), index=False)

    # comparison with the reported values
    ref = os.path.join(ROOT, "results", "eval", "table13_baselines.csv")
    if os.path.exists(ref):
        R = pd.read_csv(ref)[["scenario", "method", "AUROC"]].rename(columns={"AUROC": "AUROC_reported"})
        C = T13.merge(R, on=["scenario", "method"], how="inner"); C["abs_diff"] = (C.AUROC - C.AUROC_reported).abs()
        print("\nBaselines (pooled, nuScenes): reproduced vs reported AUROC")
        print(C[["scenario", "method", "AUROC", "AUROC_reported", "abs_diff"]].round(4).to_string(index=False))
        print(f"max |difference| = {C.abs_diff.max():.2e}")
    print("\nPer-condition AUROC (nuScenes):"); print(T11[["condition", "success_rate", "n_pos", "AUROC", "CI_lo", "CI_hi", "AUROC_v1"]].round(3).to_string(index=False))
    print("\nTemporal rule:"); print(TT.round(3).to_string(index=False))
    print("\nwritten to", a.out)


if __name__ == "__main__":
    main()
