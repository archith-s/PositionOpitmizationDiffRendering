"""
make_summary_tables.py -- the paper's collective-result tables, pooled over the five markerless captures
(~/MarkerlessCalibDatasets/run1.1 ... run1.5), as images in the style of the evaluation PDFs' tables.
Replaces the single-capture tables of "ISMR Template and Figures.pdf".

Outputs (figures/ismr_replacements/): table_<name>.pdf (vector) + .png (300 dpi), and summary_tables.json
with every number shown.
  ref_validation   reference calibration vs hand segmentation (gt_segmentation_eval.py, 10 frames / capture)
  accuracy         held-out errors of hand-eye (marker) and diff-render (markerless), per capture
  stages           held-out error after each stage: setup-joint start, stereo registration, DR
  mask_validation  SAM 2 masks vs hand segmentation (comparison report mask baseline, 10 frames / capture)
  runtime          calibration run time per capture (registration, SAM 2, DR)

Sources per capture <run>: <run>/initial_mask_methods_<run>_gt_hand_eye_dataset_sam2_suj_stereo_frozen.json
(report: held-out errors, mask baseline, DR run time), <run>/initial_mask_methods_<run>_gt_hand_eye_dataset.json
(setup-joint start, registration / SAM 2 run times), <run>/gt_segmentation_dataset/segmentation_eval.json.
Translation error e_t = distance between clevis origins (the reports' eval_mean_trans_err_mm), recomputed here for
the setup-joint and registration stages from the calibrations and the held-out kinematics.

  python make_summary_tables.py [--runs run1.1 run1.2 run1.3 run1.4 run1.5]
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default=os.path.expanduser("~/MarkerlessCalibDatasets"))
ap.add_argument("--runs", nargs="+", default=[f"run1.{k}" for k in range(1, 6)])
ap.add_argument("--out-dir", default=os.path.normpath(os.path.join(HERE, "..", "figures", "ismr_replacements")))
fa = ap.parse_args()
os.makedirs(fa.out_dir, exist_ok=True)
HE, DR = "hand-eye (marker only)", "diff-render (markerless)"


def P(x):
    return np.array(json.loads(x) if isinstance(x, str) else x, float)


def clevis_pose(T_shaft, T_grip):          # = hand_eye_diff_render_comparison.joint_model_pose
    o = T_shaft[:3, 3]
    f = T_grip[:3, 3] - o; f /= np.linalg.norm(f)
    z = T_grip[:3, 0] - f * (T_grip[:3, 0] @ f); z /= np.linalg.norm(z)
    M = np.eye(4); M[:3, :3] = np.c_[np.cross(-f, z), -f, z]; M[:3, 3] = o
    return M


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


runs = {}
for r in fa.runs:
    d = os.path.join(fa.runs_root, r)
    rep = json.load(open(os.path.join(d, f"initial_mask_methods_{r}_gt_hand_eye_dataset_sam2_suj_stereo_frozen.json")))
    meth = {m["method"]: m for m in json.load(open(os.path.join(d, f"initial_mask_methods_{r}_gt_hand_eye_dataset.json")))["methods"]}
    seg = json.load(open(os.path.join(d, "gt_segmentation_dataset", "segmentation_eval.json")))["results"]
    recs = {int(x["frame_index"]): x for x in json.load(open(os.path.join(d, "gt_hand_eye_dataset", "gripper_ground_truth.json")))}
    X = dict(gt=P(rep["cam_T_base_ground_truth"]), suj=P(meth["suj_render"]["cam_T_base_init"]),
             reg=P(rep["cam_T_base_pnp_init"]), dr=P(rep["cam_T_base_diff_render"]), marker=P(rep["cam_T_base_marker_only"]))
    B = [clevis_pose(P(recs[f]["base_T_shaft_end"]), P(recs[f]["base_T_gripper"])) for f in rep["test_frames"]]
    stage = {k: (float(np.mean([1000 * np.linalg.norm((X[k] @ b)[:3, 3] - (X["gt"] @ b)[:3, 3]) for b in B])),
                 rot_deg(X[k][:3, :3], X["gt"][:3, :3])) for k in ("suj", "reg", "dr", "marker")}
    o = rep["overall_on_test"]
    for k, m in (("dr", DR), ("marker", HE)):     # same metric as the report (float noise ~1e-6 mm)
        assert abs(stage[k][0] - o[m]["eval_mean_trans_err_mm"]) < 1e-3, f"{r}: recomputed e_t != report ({k})"
    t_reg, t_sam = meth["suj_stereo_render"]["runtime_s"], meth["sam2_suj_stereo"]["runtime_s"]
    t_dr = rep["fit_runtime_s"] - rep["runtime"]["joint"]["pnp_init_s"]    # report fit minus the handed-in start
    runs[r] = dict(seg=seg, mask=rep["mask_baseline"]["frames"], acc={k: o[k] for k in (HE, DR)}, stage=stage,
                   shift_mm=rep["registration"]["correction_mm"], n_train=len(rep["train_frames"]),
                   n_test=len(rep["test_frames"]), fit_iou=rep["health"]["fit_valid_iou"],
                   runtime=dict(registration=t_reg, sam2=t_sam, dr=t_dr, total=t_reg + t_sam + t_dr))

# ── table drawing (eval-PDF style: header row, grey summary rows) ─────────────
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42})
f2, f3 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}")


def table(name, title, header, rows, n_summary, width=6.4, col_w=None):
    h = 0.32 + 0.24 * (len(rows) + (2 if any("\n" in x for x in header) else 1))
    fig = plt.figure(figsize=(width, h))
    ax = fig.add_axes((0.01, 0.01, 0.98, 1 - 0.30 / h)); ax.set_axis_off()
    fig.text(0.5, 1 - 0.14 / h, title, ha="center", va="center", fontsize=9)
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.25)
    for (i, j), c in t.get_celld().items():
        c.set_linewidth(0.4)
        if i == 0:
            c.set_facecolor("#e6e6e6"); c.set_text_props(weight="bold")
            if any("\n" in h for h in header):
                c.set_height(c.get_height() * 1.9)
        elif i > len(rows) - n_summary:
            c.set_facecolor("#efefef")
            if j == 0:
                c.set_text_props(weight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fa.out_dir, f"table_{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"table_{name}: {len(rows)} rows")


def stats_rows(vals_by_col, fmts):
    """mean / median / std / max over pooled frames, one value per column."""
    out = []
    for lab, fn in (("mean", np.mean), ("median", np.median), ("std", np.std), ("max", np.max)):
        out.append([lab] + [fm(fn(v)) for v, fm in zip(vals_by_col, fmts)])
    return out


summary = {}
R = list(runs)

# 1. reference validation (ISMR Table 1)
keys = ["iou", "rot_err_deg", "trans_err_mm", "trans_err_inplane_mm", "trans_err_depth_mm"]
fm = [f3, f2, f2, f2, f2]
rows = [[r, str(len(runs[r]["seg"]))] + [fmt(np.mean([x[k] for x in runs[r]["seg"]])) for k, fmt in zip(keys, fm)]
        for r in R]
pooled = [[x[k] for r in R for x in runs[r]["seg"]] for k in keys]
n_all = sum(len(runs[r]["seg"]) for r in R)
rows += [[s[0], str(n_all)] + s[1:] for s in stats_rows(pooled, fm)]
table("ref_validation", f"Reference calibration vs. hand segmentation ({n_all} frames, {len(R)} captures)",
      ["capture", "frames", "IoU", "rot err [deg]", "trans err [mm]", "in-plane [mm]", "depth [mm]"], rows, 4)
summary["ref_validation"] = {"per_capture": {r: {k: float(np.mean([x[k] for x in runs[r]["seg"]])) for k in keys} for r in R},
                             "pooled": {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), std=float(np.std(v)),
                                                max=float(np.max(v))) for k, v in zip(keys, pooled)}}

# 2. held-out accuracy (ISMR Table 2, calibration accuracy)
ak = [("eval_mean_trans_err_mm", f2), ("eval_mean_rot_err_deg", f2), ("eval_mean_iou_vs_gt", f3)]
rows = [[r] + [fmt(runs[r]["acc"][m][k]) for m in (HE, DR) for k, fmt in ak] for r in R]
cols = [[runs[r]["acc"][m][k] for r in R] for m in (HE, DR) for k, _ in ak]
fmts = [fmt for _ in (HE, DR) for _, fmt in ak]
rows += [["mean"] + [fmt(np.mean(c)) for c, fmt in zip(cols, fmts)], ["std"] + [fmt(np.std(c)) for c, fmt in zip(cols, fmts)]]
table("accuracy", f"Held-out calibration accuracy vs. reference (last {runs[R[0]]['n_test']} frames of each capture, "
      f"fit on the first {runs[R[0]]['n_train']})",
      ["capture", "hand-eye\ntrans. err (mm)", "hand-eye\nrot. err (deg)", "hand-eye\nIoU",
       "diff-render\ntrans. err (mm)", "diff-render\nrot. err (deg)", "diff-render\nIoU"], rows, 2, width=7.0)
summary["accuracy"] = {r: runs[r]["acc"] for r in R}

# 3. stages
rows = [[r] + [f2(runs[r]["stage"][k][j]) for k in ("suj", "reg", "dr") for j in (0, 1)] + [f"{runs[r]['shift_mm']:.1f}"]
        for r in R]
cols = [[runs[r]["stage"][k][j] for r in R] for k in ("suj", "reg", "dr") for j in (0, 1)] + [[runs[r]["shift_mm"] for r in R]]
rows += [["mean"] + [f2(np.mean(c)) for c in cols[:-1]] + [f"{np.mean(cols[-1]):.1f}"],
         ["std"] + [f2(np.std(c)) for c in cols[:-1]] + [f"{np.std(cols[-1]):.1f}"]]
table("stages", "Held-out error after each stage of the markerless calibration",
      ["capture", "setup-joint\ntrans (mm)", "setup-joint\nrot (deg)", "registration\ntrans (mm)", "registration\nrot (deg)",
       "diff-render\ntrans (mm)", "diff-render\nrot (deg)", "registration\nshift (mm)"], rows, 2, width=7.0)
summary["stages"] = {r: dict(stage={k: dict(trans_mm=v[0], rot_deg=v[1]) for k, v in runs[r]["stage"].items()},
                             registration_shift_mm=runs[r]["shift_mm"]) for r in R}

# 4. SAM 2 masks vs hand segmentation (ISMR mask table)
keys = ["iou", "iou_dr_region", "rot_err_deg", "trans_err_mm", "trans_err_inplane_mm", "trans_err_depth_mm"]
fm = [f3, f3, f2, f2, f2, f2]
rows = [[r, str(len(runs[r]["mask"]))] + [fmt(np.mean([x[k] for x in runs[r]["mask"]])) for k, fmt in zip(keys, fm)]
        for r in R]
pooled = [[x[k] for r in R for x in runs[r]["mask"]] for k in keys]
n_all = sum(len(runs[r]["mask"]) for r in R)
rows += [[s[0], str(n_all)] + s[1:] for s in stats_rows(pooled, fm)]
table("mask_validation", f"SAM 2 masks vs. hand segmentation ({n_all} training frames, {len(R)} captures)",
      ["capture", "frames", "IoU", "IoU (DR rgn)", "rot err [deg]", "trans err [mm]", "in-plane [mm]", "depth [mm]"],
      rows, 4, width=7.0)
summary["mask_validation"] = {"per_capture": {r: {k: float(np.mean([x[k] for x in runs[r]["mask"]])) for k in keys} for r in R},
                              "pooled": {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), std=float(np.std(v)),
                                                 max=float(np.max(v))) for k, v in zip(keys, pooled)}}

# 5. run time (ISMR Table 4)
rk = ["registration", "sam2", "dr", "total"]
rows = [[r, str(runs[r]["n_train"])] + [f"{runs[r]['runtime'][k]:.1f}" for k in rk]
        + [f"{runs[r]['runtime']['total'] / runs[r]['n_train']:.2f}"] for r in R]
cols = [[runs[r]["runtime"][k] for r in R] for k in rk] + [[runs[r]["runtime"]["total"] / runs[r]["n_train"] for r in R]]
for lab, fn in (("mean", np.mean), ("std", np.std)):
    rows.append([lab, ""] + [f"{fn(c):.1f}" for c in cols[:-1]] + [f"{fn(cols[-1]):.2f}"])
table("runtime", "Markerless calibration run time (s), NVIDIA RTX 4060",
      ["capture", "images", "stereo +\nregistration", "SAM 2\nmasks", "DR passes +\noutlier check", "total",
       "total /\nimage"], rows, 2, width=6.4)
summary["runtime_s"] = {r: runs[r]["runtime"] for r in R}
summary["health_fit_valid_iou"] = {r: runs[r]["fit_iou"] for r in R}

json.dump(summary, open(os.path.join(fa.out_dir, "summary_tables.json"), "w"), indent=2)
print(f"wrote {fa.out_dir}")
