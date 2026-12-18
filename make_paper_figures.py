"""
make_paper_figures.py -- every image figure of the paper (main.tex) as one vector PDF, figures/paper_figures.pdf,
one page per figure / panel, each page the size it is printed at so the text (real, searchable text, embedded
TrueType) is 6-7 pt in the paper. Photos are embedded at ~400 dpi; outlines, markers, axes and legends are vector.

Pages (\\includegraphics[page=N]{paper_figures.pdf}):
   1-6  fig:pipeline panels: inputs, 1 setup-joint start, 2 stereo-kinematic registration, 3 SAM 2 segmentation,
        4 DR, output
   7    fig:chain       dVRK kinematic chain (dVRK manual SVG, labels enlarged; see make_fig_chain.py)
   8    fig:interface   manual alignment GUI (screenshots in figures/src, made by gui_screenshot.py)
   9    fig:mask_valid  SAM 2 mask vs hand segmentation (--mask-frame)
  10    fig:qualitative held-out frame (--test-frame), reference vs hand-eye / diff-render
  11    fig:ref_valid   reference calibration vs hand segmentation (--ref-frame of <run>/gt_segmentation_dataset)

Method (hand_eye_diff_render_method.py, default sam2_suj_stereo:frozen): setup-joint (SUJ) kinematic calibration ->
stereo-kinematic registration (translation grid) -> SAM 2 masks prompted from it -> DR with frozen masks.

Data: one capture of ~/MarkerlessCalibDatasets (--run, default run1.1, the best capture: lowest held-out DR
translation error, best fit to its own masks and best SAM 2 mask accuracy). Pooled five-capture tables: make_summary_tables.py. Nothing
is refit: the calibrations come from the run's report JSON (<run>/initial_mask_methods_<run>_gt_hand_eye_dataset_
sam2_suj_stereo_frozen.json), the SAM 2 masks / registration start from the report's init folder; the SUJ calibration
and the stereo disparity are recomputed with hand_eye_diff_render_comparison.py's own (deterministic) functions and
the SUJ calibration is checked against the run's. Ground truth / hand-eye only enter pages 9-11 (evaluation).

Run from PoseOptimizerCode/ in the diff_render env (after make_fig_chain.py has written figures/src/chain.pdf):
  python make_paper_figures.py [--run run1.1] [--png-preview]
"""
import os, sys, json, argparse, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, "hand_eye_diff_render_comparison.py")
FIGS = os.path.normpath(os.path.join(HERE, "..", "figures"))

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default=os.path.expanduser("~/MarkerlessCalibDatasets"))
ap.add_argument("--run", default="run1.1", help="capture whose figures are drawn (run1.1: the best capture)")
ap.add_argument("--out", default=os.path.join(FIGS, "paper_figures.pdf"))
ap.add_argument("--frame", type=int, default=10, help="training frame shown in the inputs / SUJ / stereo / SAM panels")
ap.add_argument("--dr-frames", type=int, nargs="+", default=[2, 9, 17])
ap.add_argument("--test-frame", type=int, default=22)
ap.add_argument("--mask-frame", type=int, default=10, help="frame of the SAM 2 mask validation figure")
ap.add_argument("--ref-frame", type=int, default=0, help="gt_segmentation_dataset frame of the reference validation")
ap.add_argument("--textwidth-in", type=float, default=7.0, help="\\textwidth of the paper (ieeeconf letter)")
ap.add_argument("--columnwidth-in", type=float, default=3.4, help="\\columnwidth of the paper")
ap.add_argument("--png-preview", action="store_true", help="also write a PNG of every page next to the PDF")
fa = ap.parse_args()

RUN_DIR = os.path.join(fa.runs_root, fa.run)
ROOT_DS = os.path.join(RUN_DIR, "gt_hand_eye_dataset")
REPORT_DIR = os.path.join(ROOT_DS, "hand_eye_diff_render_method", "report_sam2_suj_stereo")
RUN_JSON = os.path.join(RUN_DIR, f"initial_mask_methods_{fa.run}_gt_hand_eye_dataset_sam2_suj_stereo_frozen.json")
METHODS_JSON = os.path.join(RUN_DIR, f"initial_mask_methods_{fa.run}_gt_hand_eye_dataset.json")

# ── comparison-script definitions (no main block) ─────────────────────────────
src = open(CMP).read()
src = src[:src.index("# ══ Main: markerless calibration")]
sys.argv = [CMP, "--hand-eye-root", ROOT_DS, "--camera", "left",
            "--out-dir", os.path.join(tempfile.gettempdir(), "paperfigs_cmp_out"),
            "--eval-dir", os.path.join(tempfile.gettempdir(), "paperfigs_cmp_out")]
sys.path.insert(0, HERE)
G = dict(__file__=CMP, __name__="cmp_defs")
exec(compile(src, CMP, "exec"), G)
globals().update({k: v for k, v in G.items() if not k.startswith("__")})

import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
from matplotlib.lines import Line2D

run = json.load(open(RUN_JSON))
by_id = {f["frame_id"]: i for i, f in enumerate(frames)}
TRAIN = [by_id[k] for k in run["train_frames"]]
USE = [by_id[k] for k in run["inliers"]]
X_reg, X_dr = to_mm(run["cam_T_base_pnp_init"]), to_mm(run["cam_T_base_diff_render"])
X_gt, X_marker = to_mm(run["cam_T_base_ground_truth"]), to_mm(run["cam_T_base_marker_only"])
init = json.load(open(os.path.join(REPORT_DIR, "init.json")))
assert np.allclose(to_mm(init["cam_T_base_init"]), X_reg, atol=1e-6), "report start != init.json start"
X_suj = suj_calibration(TRAIN)
_m = {m["method"]: m for m in json.load(open(METHODS_JSON))["methods"]}
d_mm, d_deg = calib_change(to_mm(_m["suj_render"]["cam_T_base_init"]), X_suj, TRAIN)
print(f"{fa.run}: fit {run['generated']}, train {run['train_frames']}; recomputed SUJ vs run's: "
      f"{d_mm:.3f} mm / {d_deg:.3f} deg")
assert d_mm < 0.01 and d_deg < 0.01, "recomputed setup-joint calibration differs from the run's"

images = {i: cv2.imread(frames[i]["img_path"]) for i in range(N)}
others = {i: cv2.imread(frames[i]["other_path"]) for i in range(N)}
G["images"], G["others"] = images, others          # stereo_maps() reads these


def sam_mask(i):
    """The run's SAM 2 mask (= the frozen DR target) of frame i."""
    return cv2.imread(os.path.join(REPORT_DIR, f"mask-{frames[i]['frame_id']:04d}.png"), 0) > 127


# ══ Figure helpers ═════════════════════════════════════════════════════════════
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "pdf.fonttype": 42, "font.size": 7, "legend.fontsize": 6, "axes.linewidth": 0.5,
})
FS_TAG = 6.0          # in-image tags / legends (pt, as printed)
FS_LAB = 7.0          # figure labels
IMG_DPI = 400         # photos are resampled to this at print size
MASK_C = np.array([0.10, 0.85, 0.95])    # cyan: observed mask
INIT_C = np.array([0.95, 0.25, 0.20])    # red: rendered under the PnP init
DR_C = np.array([0.80, 0.47, 0.20])      # copper: diff-render
HE_C = np.array([1.00, 0.55, 0.00])      # orange: hand-eye (marker)
GT_C = np.array([0.00, 0.80, 0.10])      # green: reference
PANEL_W = 0.255 * fa.textwidth_in        # \panelw
PANEL_H = 0.155 * fa.textwidth_in        # \panelh
rgb = lambda i: cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
pages = []
TMP = tempfile.mkdtemp(prefix="paperfigs_")


def crop_box(cx, cy, h, ar):
    h = min(h, img_H, img_W / ar)
    w = h * ar
    x0 = int(np.clip(cx - w / 2, 0, img_W - w)); y0 = int(np.clip(cy - h / 2, 0, img_H - h))
    return x0, y0, int(round(x0 + w)), int(round(y0 + h))


def blend(img, m, c, a):
    out = img.copy(); m = m.astype(bool)
    out[m] = (1 - a) * out[m] + a * c
    return out


def contour(ax, m, c, lw, ls="-", z=3):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for k in cs:
        k = k[:, 0].astype(float)
        k = np.vstack([k, k[:1]])
        ax.plot(k[:, 0] + 0.5, k[:, 1] + 0.5, color=c, lw=lw, ls=ls, zorder=z, solid_joinstyle="round")


def show(ax, img, box):
    """Crop `box` (x0, y0, x1, y1) of a float RGB image, resample to IMG_DPI at the axes' printed size, draw it in
    full-image pixel coordinates (so vector overlays use image coordinates)."""
    x0, y0, x1, y1 = box
    fig = ax.figure
    w_in = ax.get_position().width * fig.get_figwidth()
    crop = np.clip(img[y0:y1, x0:x1], 0, 1)
    tw = int(round(w_in * IMG_DPI))
    if tw < crop.shape[1]:
        crop = cv2.resize(crop, (tw, int(round(tw * crop.shape[0] / crop.shape[1]))), interpolation=cv2.INTER_AREA)
    ax.imshow(crop, extent=(x0, x1, y1, y0), interpolation="none")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_axis_off()


def new_fig(w, h):
    return plt.figure(figsize=(w, h))


def axes(fig, rect):
    ax = fig.add_axes(rect); ax.set_axis_off()
    return ax


def save(fig, name):
    p = os.path.join(TMP, f"{len(pages) + 1:02d}_{name}.pdf")
    fig.savefig(p)
    if fa.png_preview:
        fig.savefig(p[:-4] + ".png", dpi=300)
    plt.close(fig)
    pages.append((name, p))
    print(f"page {len(pages):2d}: {name}")


def tag(ax, s, xy=(0.03, 0.97), ha="left", va="top", fs=FS_TAG):
    ax.text(*xy, s, transform=ax.transAxes, fontsize=fs, color="white", ha=ha, va=va, zorder=10,
            bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.6), ec="none"))


def legend(ax, handles, loc="upper left", fs=FS_TAG, **kw):
    lg = ax.legend(handles=handles, loc=loc, fontsize=fs, frameon=True, framealpha=0.85, borderpad=0.35,
                   handlelength=1.2, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3, **kw)
    lg.get_frame().set_linewidth(0); lg.set_zorder(10)
    return lg


SUJ_C = np.array([0.95, 0.25, 0.20])    # red: setup-joint calibration
REG_C = np.array([1.00, 0.85, 0.10])    # yellow: after stereo-kinematic registration (= DR start)


# ══ Pages 1-6: pipeline panels ═════════════════════════════════════════════════
fi = by_id[fa.frame]
AR = PANEL_W / PANEL_H
m_sam = sam_mask(fi)
sil_suj, sil_reg = render_mask(X_suj, fi), render_mask(X_reg, fi)
ys, xs = np.nonzero(m_sam | sil_suj | sil_reg)
CROP = crop_box(xs.mean(), ys.mean(), max(1.25 * np.ptp(ys), 1.15 * np.ptp(xs) / AR, 560), AR)


def cad_render(size=700):
    from pytorch3d.renderer import (look_at_view_transform, FoVPerspectiveCameras, PointLights,
                                    HardPhongShader, Materials)
    v = verts.float().to(device) - to_torch(SPHERE_C_NP)
    mesh = Meshes(verts=[v], faces=[faces.to(device)],
                  textures=TexturesVertex(verts_features=[torch.full_like(v, 0.78)]))
    R, T = look_at_view_transform(dist=SPHERE_R * 3.4, elev=25, azim=50, up=((0, -1, 0),), device=device)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=40, device=device)
    lights = PointLights(location=to_torch(np.array([[60., -80., 120.]])), device=device)
    rend = MeshRenderer(MeshRasterizer(cam, RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)),
                        HardPhongShader(device=device, cameras=cam, lights=lights,
                                        materials=Materials(specular_color=((0.6, 0.6, 0.6),), shininess=30,
                                                            device=device),
                                        blend_params=BlendParams(background_color=(1, 1, 1))))
    with torch.no_grad():
        im = to_np(rend(mesh)[0, ..., :3].clamp(0, 1).cpu())
    ys, xs = np.nonzero(im.min(2) < 0.98)
    p = 15
    return im[max(0, ys.min() - p):ys.max() + p, max(0, xs.min() - p):xs.max() + p]


# -- Inputs: stereo pair, CAD model, joint readings (PSM + setup joints)
fig = new_fig(PANEL_W, PANEL_H)
sbox = crop_box(xs.mean(), ys.mean(), 900, 16 / 9)
lw_ = 0.50
for k, (im, lab) in enumerate([(rgb(fi), "left"),
                               (cv2.cvtColor(others[fi], cv2.COLOR_BGR2RGB).astype(np.float32) / 255, "right")]):
    h_ax = lw_ * PANEL_W / (16 / 9) / PANEL_H
    ax = axes(fig, (0.0, 1 - (k + 1) * h_ax - k * 0.02, lw_, h_ax))
    show(ax, im, sbox); tag(ax, lab, xy=(0.04, 0.94))
ax = axes(fig, (0.54, 0.40, 0.44, 0.58))
ax.imshow(cad_render(), interpolation="none"); ax.set_axis_off()
fig.text(0.76, 0.36, "clevis CAD model", fontsize=FS_TAG, ha="center", va="center")
ax = axes(fig, (0.53, 0.0, 0.47, 0.30)); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
jx, jy = [0.03, 0.12, 0.21, 0.29], [0.30, 0.70, 0.45, 0.78]
ax.plot(jx, jy, color="0.35", lw=1.6, solid_capstyle="round", zorder=1)
ax.scatter(jx[:3], jy[:3], s=9, c="white", edgecolors="0.2", linewidths=0.6, zorder=2)
ax.text(0.68, 0.66, r"$q_1, q_2, \ldots, q_N$", fontsize=FS_LAB, ha="center", va="center")
ax.text(0.62, 0.22, "PSM + SUJ", fontsize=FS_TAG, ha="center", va="center")
save(fig, "pipeline_inputs")

# -- 1: setup-joint start (clevis rendered under the SUJ calibration, off the instrument)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, blend(rgb(fi), sil_suj, SUJ_C, 0.5), CROP)
contour(ax, sil_suj, SUJ_C, 0.8)
legend(ax, [Patch(fc=SUJ_C, ec=SUJ_C, alpha=0.7, label=r"clevis under ${}^{C}T_{B}^{SUJ}$")], loc="lower left")
save(fig, "pipeline_suj")

# -- 2: stereo-kinematic registration (disparity, clevis points before / after the translation search)
disp, _ = stereo_maps(fi)
s_ = STEREO_SCALE
dfull = cv2.resize(disp, (img_W, img_H), interpolation=cv2.INTER_NEAREST)
x0, y0, x1, y1 = CROP
win = dfull[y0:y1, x0:x1]
lo, hi = np.percentile(win[win > 0], [2, 98]) if (win > 0).any() else (0, 1)
cm = plt.get_cmap("magma")((np.clip(dfull, lo, hi) - lo) / max(hi - lo, 1e-6))[..., :3].astype(np.float32)
cm[dfull <= 0] = 0.15
pts = verts_np[np.random.default_rng(0).choice(len(verts_np), min(REG_PTS, len(verts_np)), replace=False)]


def proj_pts(X, i):
    T = RECT @ X @ frames[i]["B"]
    c = T[:3, :3] @ pts.T + T[:3, 3:4]
    uv = frames[i]["K3"] @ c
    return (uv[:2] / uv[2]).T


p_suj, p_reg = proj_pts(X_suj, fi), proj_pts(X_reg, fi)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, cm * 0.85, CROP)
ax.plot(p_suj[:, 0], p_suj[:, 1], ".", ms=1.4, color=SUJ_C, zorder=4)
ax.plot(p_reg[:, 0], p_reg[:, 1], ".", ms=1.4, color=REG_C, zorder=4)
a0, a1 = p_suj.mean(0), p_reg.mean(0)
ax.add_patch(FancyArrowPatch(a0, a1, arrowstyle="-|>", mutation_scale=6, lw=0.8, color="white", zorder=5,
                             shrinkA=2, shrinkB=2))
legend(ax, [Line2D([], [], ls="", marker="o", ms=2.5, color=SUJ_C, label=r"${}^{C}T_{B}^{SUJ}$"),
            Line2D([], [], ls="", marker="o", ms=2.5, color=REG_C, label=r"${}^{C}T_{B}^{(0)}$"),
            Patch(fc=plt.get_cmap("magma")(0.7), label="stereo disparity")], loc="lower left")
tag(ax, f"{run['registration']['correction_mm']:.0f} mm shift, all frames", xy=(0.97, 0.96), ha="right")
save(fig, "pipeline_reg")

# -- 3: SAM 2 segmentation (prompt from the registration; excluded regions at the final estimate darkened)
pr = sam2_prompt(X_reg, fi)
V = valid_map(frames[fi], X_dr) > 0.5
img = rgb(fi); img[~V] *= 0.3
img = blend(img, m_sam & V, MASK_C, 0.45)
img = blend(img, m_sam & ~V, MASK_C, 0.18)
bx = pr["box"]
SCROP = crop_box((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, max(1.45 * (bx[3] - bx[1]), 1.3 * (bx[2] - bx[0]) / AR), AR)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, img, SCROP)
contour(ax, m_sam, MASK_C, 0.7)
ax.add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec=REG_C, lw=0.9, ls="--",
                       zorder=4))
for px, py in pr["pos"]:
    ax.plot(px, py, "*", ms=5, mfc=REG_C, mec="k", mew=0.3, zorder=5)
legend(ax, [Line2D([], [], color=REG_C, lw=0.9, ls="--", marker="*", ms=4, mec="k", mew=0.3, label="prompt"),
            Patch(fc=MASK_C, ec=MASK_C, alpha=0.7, label=r"mask $S_i^{obs}$"),
            Patch(fc=(0.12, 0.12, 0.12), label="excluded from loss")], loc="upper left")
save(fig, "pipeline_sam")

# -- 4: DR before / after on a few frames
sel = [by_id[k] for k in fa.dr_frames]
fig = new_fig(PANEL_W, PANEL_H)
ncol, lab_w = len(sel), 0.075
cw, ch = (1 - lab_w) / ncol, 0.5
for c, i in enumerate(sel):
    m = sam_mask(i)
    r0, r1 = render_mask(X_reg, i), render_mask(X_dr, i)
    ys_, xs_ = np.nonzero(m | r1 | r0)
    car = cw * PANEL_W / (ch * PANEL_H)
    hh = 1.15 * max(np.ptp(ys_), np.ptp(xs_) / car)
    cbox = crop_box(xs_.mean(), ys_.mean(), hh, car)
    for rr, (rm, col) in enumerate([(r0, REG_C), (r1, DR_C)]):
        ax = axes(fig, (lab_w + c * cw + 0.006, 1 - (rr + 1) * ch + 0.008, cw - 0.012, ch - 0.016))
        img = blend(rgb(i) * 0.8, m, MASK_C, 0.45)
        img = blend(img, rm, col, 0.45)
        show(ax, img, cbox)
        contour(ax, rm, col, 0.6)
        if rr == 0:
            tag(ax, f"frame {frames[i]['frame_id']}", xy=(0.05, 0.95))
for rr, lab in enumerate([r"${}^{C}T_{B}^{(0)}$", r"${}^{C}T_{B}^{DR}$"]):
    fig.text(lab_w / 2, 1 - (rr + 0.5) * ch, lab, rotation=90, ha="center", va="center", fontsize=FS_LAB)
save(fig, "pipeline_dr")

# -- Output: held-out frame under the DR calibration
ti = by_id[fa.test_frame]
r1 = render_mask(X_dr, ti)
ys_, xs_ = np.nonzero(r1)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, blend(rgb(ti), r1, DR_C, 0.5), crop_box(xs_.mean(), ys_.mean() + 40, 720, AR))
contour(ax, r1, DR_C, 0.8)
tag(ax, f"held-out frame {fa.test_frame}")
save(fig, "pipeline_output")


# ══ Page 7: kinematic chain (dVRK manual SVG -> PDF, made by make_fig_chain.py) ═══
chain_pdf = os.path.join(FIGS, "src", "chain.pdf")
if not os.path.exists(chain_pdf):
    raise SystemExit(f"{chain_pdf} missing -- run make_fig_chain.py first")
pages.append(("chain", chain_pdf)); print(f"page {len(pages):2d}: chain (from {chain_pdf})")


# ══ Page 8: manual alignment interface ═════════════════════════════════════════
# Screenshots: run1.1 reference set, frame 10 (gui_screenshot.py on a copy of
# ~/MarkerlessCalibDatasets/run1.1/hand_eye_rodrigues_dataset).
# gui_big: window at ~1:1 image scale (status text and overlay at native resolution); gui_small: narrow window,
# so the Qt slider labels are large relative to the slider panel. Crops (pixel boxes) found by inspection.
big = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "gui_big.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
small = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "gui_small.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
B_STATUS = (16, 114, 730, 246)       # status text block
B_TOOL = (600, 600, 1400, 1030)       # projected instrument overlay
B_SLIDERS = (14, 512, 572, 730)      # Qt sliders (narrow window)
W = fa.columnwidth_in
hs = [W * (b[3] - b[1]) / (b[2] - b[0]) for b in (B_STATUS, B_TOOL, B_SLIDERS)]
gap = 0.04
H = sum(hs) + 2 * gap
fig = new_fig(W, H)
y = H
for (b, im), h, letters in zip([(B_STATUS, big), (B_TOOL, big), (B_SLIDERS, small)], hs,
                               [[("a", 0.985, 0.5)], [("b", 0.03, 0.93)],
                                [("c", 0.985, 0.86), ("d", 0.985, 0.50), ("e", 0.985, 0.14)]]):
    y -= h
    ax = axes(fig, (0, y / H, 1, h / H))
    show(ax, im, b)
    for L, lx, ly in letters:
        ax.text(lx, ly, L, transform=ax.transAxes, fontsize=FS_LAB, fontweight="bold", ha="center", va="center",
                zorder=10, bbox=dict(boxstyle="circle,pad=0.18", fc=(1, 0.85, 0.1), ec="black", lw=0.4))
    y -= gap
save(fig, "interface")


# ══ Page 9: SAM 2 mask vs hand segmentation (frame --mask-frame) ══════════════
sys.path.insert(0, os.path.expanduser("~/hand_eye_collection_scripts"))
import gt_segmentation_eval as seg
mb = {r["frame_id"]: r for r in run["mask_baseline"]["frames"]}[fa.mask_frame]
mi = by_id[fa.mask_frame]
hand_dir = run["mask_baseline"]["hand_segmentation_dir"]
ann = seg.load_annotations(hand_dir)
hand = cv2.imread(os.path.join(hand_dir, ann["frames"][str(fa.mask_frame)]["mask"]), cv2.IMREAD_GRAYSCALE) > 127
gen = sam_mask(mi)
v = valid_map(frames[mi], X_dr) > 0.5
model = seg.ClevisModel(os.path.join(args.model_root, "joint.stl"))
fm = {k: seg.render_silhouette(model, np.array(mb[f"pose_{k}_fit"]), frames[mi]["K3"], (img_W, img_H)) > 127
      for k in ("hand", "auto")}
x0, y0, x1, y1 = seg.crop_window([hand, gen, fm["hand"], fm["auto"]], (img_W, img_H))
side = max(x1 - x0, y1 - y0)
mbox = crop_box((x0 + x1) / 2, (y0 + y1) / 2, side, 1.0)
img8 = cv2.cvtColor(images[mi], cv2.COLOR_BGR2RGB)
p_iou = seg.iou_panel(img8, hand, gen).astype(np.float32) / 255
p_iou[~v] *= 0.35
W = fa.columnwidth_in
pw = (W - 0.06) / 2
leg_h = 0.42
H = pw + leg_h + 0.17
fig = new_fig(W, H)
axL = axes(fig, (0, leg_h / H, pw / W, pw / H))
axR = axes(fig, ((pw + 0.06) / W, leg_h / H, pw / W, pw / H))
show(axL, p_iou, mbox)
show(axR, rgb(mi), mbox)
for msk, col, lw, ls in [(gen, (1, 0, 0), 0.8, "-"), (fm["auto"], (1, 0, 1), 0.8, "-"),
                         (fm["hand"], (0, 1, 1), 0.8, "-"), (hand, (0, 0.85, 0), 0.8, "--")]:
    contour(axR, msk, col, lw, ls)
for ax, L in ((axL, "(a) mask overlap"), (axR, "(b) best-fit clevis poses")):
    ax.text(0.5, 1.0 + 0.03 / pw, L, transform=ax.transAxes, fontsize=FS_LAB, ha="center", va="bottom")
kw = dict(fontsize=FS_TAG, frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.2, borderaxespad=0)
axL.legend(handles=[Patch(color=(1, 0.86, 0), label="overlap"), Patch(color=(1, 0, 0), label="SAM 2 only"),
                    Patch(color=(0, 0.78, 0), label="hand-drawn only"),
                    Patch(color=(0.3, 0.3, 0.3), label="excluded from loss")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
axR.legend(handles=[Line2D([], [], color=(1, 0, 0), lw=1, label="SAM 2 mask"),
                    Line2D([], [], color=(0, 0.85, 0), lw=1, ls="--", label="hand-drawn mask"),
                    Line2D([], [], color=(1, 0, 1), lw=1, label="fit to SAM 2"),
                    Line2D([], [], color=(0, 1, 1), lw=1, label="fit to hand-drawn")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
save(fig, "mask_valid")
print(f"  frame {fa.mask_frame}: IoU {mb['iou']:.3f}, DR-region IoU {mb['iou_dr_region']:.3f}, "
      f"rot {mb['rot_err_deg']:.2f} deg, trans {mb['trans_err_mm']:.2f} mm")


# ══ Page 10: qualitative comparison, held-out frame ═══════════════════════════
qi = by_id[fa.test_frame]
tr = {r["frame_id"]: r for r in run["test_frame_results"]}[fa.test_frame]
rows = [("Hand-eye (marker)", X_marker, HE_C, tr["hand-eye (marker only)"]),
        ("Differentiable rendering (ours)", X_dr, DR_C, tr["diff-render (markerless)"])]
sil = {"gt": render_mask(X_gt, qi)}
for name, X, _, _ in rows:
    sil[name] = render_mask(X, qi)
ys, xs = np.nonzero(np.logical_or.reduce(list(sil.values())))
W = fa.columnwidth_in
pw = (W - 0.05) / 2
ar = 1.25
ph = pw / ar
title_h, head_h = 0.17, 0.14
H = head_h + 2 * (title_h + ph) + 0.03
qbox = crop_box(xs.mean(), ys.mean(), 1.25 * max(np.ptp(ys), np.ptp(xs) / ar), ar)


def draw_axes(ax, T, K):
    def proj(p):
        pc = T[:3, :3] @ np.asarray(p, float) + T[:3, 3]
        return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
    o = proj([0, 0, 0])
    for e, col in zip(np.eye(3) * 15.0, [(0.2, 0.2, 0.86), (0.2, 0.86, 0.2), (0.86, 0.2, 0.2)]):
        q = proj(e)
        ax.plot([o[0], q[0]], [o[1], q[1]], color=col, lw=0.9, zorder=4, solid_capstyle="round")


fig = new_fig(W, H)
for c, lab in enumerate(["Reference", "Estimate"]):
    fig.text((c * (pw + 0.05) + pw / 2) / W, 1 - 0.07 / H, lab, fontsize=FS_LAB, fontweight="bold",
             ha="center", va="center")
y = H - head_h
for name, X, col, met in rows:
    y -= title_h
    fig.text(0.5, (y + title_h * 0.45) / H,
             f"{name}:  {met['trans_err_mm']:.2f} mm,  {met['rot_err_deg']:.2f}°"
             f",  IoU {met['iou_vs_gt']:.3f}", fontsize=FS_LAB, ha="center", va="center")
    y -= ph
    for c, (key, X_, cc) in enumerate([("gt", X_gt, GT_C), (name, X, col)]):
        ax = axes(fig, (c * (pw + 0.05) / W, y / H, pw / W, ph / H))
        show(ax, blend(rgb(qi), sil[key], cc, 0.5), qbox)
        contour(ax, sil[key], cc, 0.6)
        draw_axes(ax, frame_poses_np(X_, frames[qi])[0], frames[qi]["K3"])
save(fig, "qualitative")


# ══ Page 11: reference calibration vs hand segmentation (<run>/gt_segmentation_dataset, --ref-frame) ═══
# Rebuilt with gt_segmentation_eval.py's own functions (same model, silhouette, seed and restarts as its evaluation;
# the reference frame is the first evaluated, so the fit's random starts are the evaluation's).
SEG_DIR = os.path.join(RUN_DIR, "gt_segmentation_dataset")
recs = {int(r["frame_index"]): r for r in seg.load_gt_records(SEG_DIR)}
sann = seg.load_annotations(SEG_DIR)
evaluated = [k for k in sorted(recs) if sann["frames"].get(str(k), {}).get("status") == "saved"]
assert evaluated and evaluated[0] == fa.ref_frame, "--ref-frame must be the first evaluated frame (fit seeding)"
rec = recs[fa.ref_frame]
drawn = cv2.imread(os.path.join(SEG_DIR, sann["frames"][str(fa.ref_frame)]["mask"]), cv2.IMREAD_GRAYSCALE) > 127
rimg = cv2.imread(os.path.join(SEG_DIR, seg.rect_image(rec)))
Kr = seg.rect_camera_matrix(rec)
size = (drawn.shape[1], drawn.shape[0])
T_ref = seg.cam_T_joint_model(np.array(rec["cam_T_shaft_end"], float), np.array(rec["cam_T_gripper"], float))
gt_m = seg.render_silhouette(model, T_ref, Kr, size) > 127
T_fit = seg.fit_pose_to_mask(model, Kr, drawn, T_ref, seg.crop_window([gt_m, drawn], size, margin_frac=0.5), 4,
                             np.random.default_rng(0))
fit_m = seg.render_silhouette(model, T_fit, Kr, size) > 127
ref_iou, perr = seg.iou(gt_m, drawn), seg.pose_error(T_ref, T_fit)
logged = {r["frame_index"]: r for r in json.load(open(os.path.join(SEG_DIR, "segmentation_eval.json")))["results"]}
print(f"  reference frame {fa.ref_frame}: IoU {ref_iou:.3f} (evaluation: {logged[fa.ref_frame]['iou']:.3f}), "
      f"rot {perr['rot_err_deg']:.2f} deg, trans {perr['trans_err_mm']:.2f} mm "
      f"(evaluation: {logged[fa.ref_frame]['rot_err_deg']:.2f} / {logged[fa.ref_frame]['trans_err_mm']:.2f})")
x0, y0, x1, y1 = seg.crop_window([gt_m, drawn, fit_m], size)
rbox = crop_box((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), 1.0)
rrgb = cv2.cvtColor(rimg, cv2.COLOR_BGR2RGB)
W = fa.columnwidth_in
pw = (W - 0.06) / 2
leg_h = 0.30
H = pw + leg_h + 0.17
fig = new_fig(W, H)
axL = axes(fig, (0, leg_h / H, pw / W, pw / H))
axR = axes(fig, ((pw + 0.06) / W, leg_h / H, pw / W, pw / H))
show(axL, seg.iou_panel(rrgb, drawn, gt_m).astype(np.float32) / 255, rbox)
show(axR, rrgb.astype(np.float32) / 255, rbox)
for msk, col, ls in [(gt_m, (1, 0, 0), "-"), (fit_m, (0, 1, 1), "-"), (drawn, (0, 0.78, 0), "--")]:
    contour(axR, msk, col, 0.8, ls)
for ax, L in ((axL, "(a) silhouette overlap"), (axR, "(b) best-fit clevis pose")):
    ax.text(0.5, 1.0 + 0.03 / pw, L, transform=ax.transAxes, fontsize=FS_LAB, ha="center", va="bottom")
axL.legend(handles=[Patch(color=(1, 0.86, 0), label="overlap"), Patch(color=(1, 0, 0), label="reference only"),
                    Patch(color=(0, 0.78, 0), label="hand-drawn only")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
axR.legend(handles=[Line2D([], [], color=(1, 0, 0), lw=1, label="reference"),
                    Line2D([], [], color=(0, 1, 1), lw=1, label="best fit to drawn"),
                    Line2D([], [], color=(0, 0.78, 0), lw=1, ls="--", label="hand-drawn")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
save(fig, "ref_valid")


# ══ Assemble ══════════════════════════════════════════════════════════════════
subprocess.run(["pdfunite"] + [p for _, p in pages] + [fa.out], check=True)
with open(os.path.splitext(fa.out)[0] + "_pages.txt", "w") as fh:
    for k, (n, _) in enumerate(pages, 1):
        fh.write(f"{k}\t{n}\n")
print(f"wrote {fa.out} ({len(pages)} pages)")
