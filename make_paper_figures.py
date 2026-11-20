"""
make_paper_figures.py -- every image figure of the paper (main2.tex) as one vector PDF,
figures/paper_figures.pdf, one page per figure / panel, each page the size it is printed at so the text
(real, searchable text, embedded TrueType) is 6-7 pt in the paper. Photos are embedded at ~400 dpi; outlines,
markers, axes and legends are vector.

Pages (\\includegraphics[page=N]{figures/paper_figures.pdf}):
   1-6  fig:pipeline panels: inputs, 1 tip, 2 segmentation, 3 PnP, 4 DR, output
   7    fig:chain      dVRK kinematic chain (dVRK manual SVG, labels enlarged; see make_fig_chain.py)
   8    fig:interface  manual alignment GUI (screenshots in figures/src, made by gui_screenshot.py)
   9    fig:mask_valid generated mask vs hand segmentation, frame 11
  10    fig:qualitative held-out frame 15, reference vs hand-eye / diff-render
  11    fig:ref_valid  reference calibration vs hand segmentation, frame 0 (from ISMR Template and Figures.pdf)

Data: the markerless run whose numbers the paper reports (Eval_Results_DiffRender_HandEye/
eval_gt_dataset_markerless_dr_comparison.json, the 2026-11-01T16:32 fit on gt_dataset). The fit is not rerun
(non-deterministic): its calibrations and the mask-baseline fit poses are read from the JSON; the deterministic
steps before it (stereo tool box, first-pass box-GrabCut masks, PnP) are recomputed with
hand_eye_diff_render_comparison.py's own functions (its definitions are executed, its main block is not) and the
recomputed PnP is checked against the JSON's. Final-pass masks are the ones on disk (rebuilt from the final
calibration, JSON auto_masks.note).

Run from PoseOptimizerCode/ in the diff_render env (after make_fig_chain.py has written figures/src/chain.pdf):
  python make_paper_figures.py
"""
import os, sys, json, argparse, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, "hand_eye_diff_render_comparison.py")
FIGS = os.path.normpath(os.path.join(HERE, "..", "figures"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(FIGS, "paper_figures.pdf"))
ap.add_argument("--frame", type=int, default=14, help="training frame shown in the inputs/tip/seg panels")
ap.add_argument("--dr-frames", type=int, nargs="+", default=[1, 8, 12])
ap.add_argument("--test-frame", type=int, default=15)
ap.add_argument("--mask-frame", type=int, default=11, help="frame of the generated-mask validation figure")
ap.add_argument("--textwidth-in", type=float, default=7.0, help="\\textwidth of the paper (ieeeconf letter)")
ap.add_argument("--columnwidth-in", type=float, default=3.4, help="\\columnwidth of the paper")
ap.add_argument("--png-preview", action="store_true", help="also write a PNG of every page next to the PDF")
fa = ap.parse_args()

# ── comparison-script definitions (no main block) ─────────────────────────────
src = open(CMP).read()
src = src[:src.index("# ══ Main: markerless calibration")]
sys.argv = [CMP]
sys.path.insert(0, HERE)
G = dict(__file__=CMP, __name__="cmp_defs")
exec(compile(src, CMP, "exec"), G)
globals().update({k: v for k, v in G.items() if not k.startswith("__")})

import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, Circle
from matplotlib.lines import Line2D

RUN_JSON = os.path.join(HERE, "..", "Eval_Results_DiffRender_HandEye", "eval_gt_dataset_markerless_dr_comparison.json")
run = json.load(open(RUN_JSON))
by_id = {f["frame_id"]: i for i, f in enumerate(frames)}
TRAIN = [by_id[k] for k in run["train_frames"]]
X_init_json, X_dr = to_mm(run["cam_T_base_pnp_init"]), to_mm(run["cam_T_base_diff_render"])
with open(os.path.join(ROOT, VARIANTS_JSON)) as fh:
    _meta = json.load(fh)["meta"]
X_gt, X_marker = to_mm(_meta["cam_T_base_post_alignment"]), to_mm(_meta["cam_T_base_pre_alignment"])
print(f"run: fit {run['generated_fit']}, train {run['train_frames']}")

# ── recompute stereo boxes, first-pass masks, PnP (deterministic) ─────────────
images = {i: cv2.imread(frames[i]["img_path"]) for i in range(N)}
lefts = {i: cv2.imread(frames[i]["left_path"]) for i in TRAIN}
cache = os.path.join(OUT_DIR, "debug", "paper_fig_cache.npz")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    boxes, nears, box_masks, dbgs = z["boxes"].item(), z["nears"].item(), z["box_masks"].item(), z["dbgs"].item()
else:
    dbgs, res = {}, {}
    for i in TRAIN:
        dbgs[i] = {}
        res[i] = tip_candidates(lefts[i], images[i], debug=dbgs[i])
    first = [res[i][0][0] for i in TRAIN if res[i][0]]            # same pick as stereo_boxes()
    d_med = float(np.median([c[1] for c in first]))
    boxes, nears = {}, {}
    for i in TRAIN:
        c = res[i][0]
        agree = [x for x in c if abs(x[1] / d_med - 1) <= DEPTH_AGREE]
        pick = agree[0] if agree else (c[0] if c else None)
        boxes[i], nears[i] = (pick[2] if pick else None), res[i][1]
    box_masks = {i: box_grabcut(images[i], boxes[i], nears[i]) for i in TRAIN}
    np.savez_compressed(cache, boxes=boxes, nears=nears, box_masks=box_masks, dbgs=dbgs)
USE = [i for i in TRAIN if boxes[i] is not None and box_masks[i].sum() > 0]
assert [frames[i]["frame_id"] for i in USE] == run["tip_found"], "tip-found frames differ from the run"
d_mm, d_deg = calib_change(X_init_json, pnp_init(USE, box_masks), USE)
print(f"recomputed PnP vs run's PnP init: {d_mm:.3f} mm / {d_deg:.3f} deg")
if d_mm > 0.5 or d_deg > 0.5:
    print("WARNING: recomputed first-pass masks do not reproduce the run's PnP (panel 3 dots may differ)")
X_init = X_init_json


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


def final_mask(i):
    return cv2.imread(os.path.join(OUT_DIR, "masks", f"mask-{frames[i]['frame_id']:04d}.png"), 0) > 0


# ══ Pages 1-6: pipeline panels ═════════════════════════════════════════════════
fi = by_id[fa.frame]
bx = boxes[fi]
bcx, bcy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
AR = PANEL_W / PANEL_H
CROP = crop_box(bcx, bcy + 40, max(720, 1.12 * (bx[3] - bx[1]), 1.12 * (bx[2] - bx[0]) / AR), AR)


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


# -- Inputs
fig = new_fig(PANEL_W, PANEL_H)
sbox = crop_box(bcx, bcy + 80, 900, 16 / 9 * 1.0)
lw_ = 0.50
for k, (im, lab) in enumerate([(cv2.cvtColor(lefts[fi], cv2.COLOR_BGR2RGB).astype(np.float32) / 255, "left"),
                               (rgb(fi), "right")]):
    h_ax = lw_ * PANEL_W / (16 / 9) / PANEL_H
    ax = axes(fig, (0.0, 1 - (k + 1) * h_ax - k * 0.02, lw_, h_ax))
    show(ax, im, sbox); tag(ax, lab, xy=(0.04, 0.94))
ax = axes(fig, (0.54, 0.40, 0.44, 0.58))
cad = cad_render()
ax.imshow(cad, interpolation="none"); ax.set_axis_off()
fig.text(0.76, 0.36, "clevis CAD model", fontsize=FS_TAG, ha="center", va="center")
ax = axes(fig, (0.53, 0.0, 0.47, 0.30)); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
jx, jy = [0.03, 0.12, 0.21, 0.29], [0.30, 0.70, 0.45, 0.78]
ax.plot(jx, jy, color="0.35", lw=1.6, solid_capstyle="round", zorder=1)
ax.scatter(jx[:3], jy[:3], s=9, c="white", edgecolors="0.2", linewidths=0.6, zorder=2)
ax.text(0.68, 0.66, r"$q_1, q_2, \ldots, q_N$", fontsize=FS_LAB, ha="center", va="center")
ax.text(0.68, 0.22, "joint readings", fontsize=FS_TAG, ha="center", va="center")
save(fig, "pipeline_inputs")

# -- 1: tip localization
dg = dbgs[fi]
s = dg["scale"]
up = lambda m: cv2.resize(m.astype(np.uint8), (img_W, img_H), interpolation=cv2.INTER_NEAREST) > 0
blob = dg["blobs"][tuple(bx)]
NEAR_C = np.array([0.25, 0.45, 1.0])
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, blend(rgb(fi), nears[fi] > 0, NEAR_C, 0.35), CROP)
contour(ax, up(dg["cand"]) & ~up(blob["blob"]), "white", 0.4)
contour(ax, up(blob["blob"]), (1.0, 0.85, 0.1), 0.8)
ax.add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec=(1, 0.15, 0.15), lw=1.0, zorder=4))
tx, ty = blob["tip_xy"]
ax.plot(tx * s, ty * s, "o", ms=3.2, mfc=(1, 0.15, 0.15), mec="white", mew=0.5, zorder=5)
legend(ax, [Patch(fc=NEAR_C, alpha=0.6, label="in front of table"),
            Line2D([], [], color=(1.0, 0.85, 0.1), lw=1.2, label="metallic region"),
            Line2D([], [], color=(1, 0.15, 0.15), lw=1.0, marker="o", ms=3, mec="white", mew=0.4,
                   label="tip and box")], loc="lower left")
save(fig, "pipeline_tip")

# -- 2: segmentation (final-pass mask, excluded regions darkened)
m = final_mask(fi)
V = valid_map(frames[fi], X_dr) > 0.5
img = rgb(fi); img[~V] *= 0.3
img = blend(img, m & V, MASK_C, 0.45)
img = blend(img, m & ~V, MASK_C, 0.18)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, img, CROP)
contour(ax, m, MASK_C, 0.7)
legend(ax, [Patch(fc=MASK_C, ec=MASK_C, alpha=0.7, label=r"mask $S_i^{obs}$"),
            Patch(fc=(0.12, 0.12, 0.12), label="excluded from loss")], loc="lower left")
save(fig, "pipeline_seg")

# -- 3: PnP correspondences over all training frames
K3 = frames[0]["K3"]
dots = np.array([[np.nonzero(box_masks[i])[1].mean(), np.nonzero(box_masks[i])[0].mean()] for i in USE])
crosses = []
for i in USE:
    p = RECT @ X_init @ frames[i]["B"]
    c = p[:3, :3] @ SPHERE_C_NP + p[:3, 3]
    crosses.append((K3 @ c)[:2] / c[2])
crosses = np.array(crosses)
pts = np.vstack([dots, crosses])
bg = np.mean([rgb(i) for i in USE], axis=0) * 0.75
cx, cy = pts.mean(0)
pbox = crop_box(cx, cy - 25, max(np.ptp(pts[:, 1]) + 230, (np.ptp(pts[:, 0]) + 160) / AR), AR)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, bg, pbox)
for d, c in zip(dots, crosses):
    ax.plot([d[0], c[0]], [d[1], c[1]], color=(1, 0.9, 0.3), lw=0.6, zorder=3)
ax.plot(dots[:, 0], dots[:, 1], "o", ms=2.8, mfc=MASK_C, mec="k", mew=0.3, zorder=4)
ax.plot(crosses[:, 0], crosses[:, 1], "x", ms=3.2, mew=0.9, color=INIT_C, zorder=4)
legend(ax, [Line2D([], [], ls="", marker="o", ms=3, mfc=MASK_C, mec="k", mew=0.3, label="mask centroid"),
            Line2D([], [], ls="", marker="x", ms=3.5, mew=0.9, color=INIT_C,
                   label=r"clevis centre, ${}^{C}T_{B}^{(0)}$")], loc="upper left")
tag(ax, f"{len(USE)} training frames", xy=(0.97, 0.04), ha="right", va="bottom")
save(fig, "pipeline_pnp")

# -- 4: DR before / after on a few frames
sel = [by_id[k] for k in fa.dr_frames]
fig = new_fig(PANEL_W, PANEL_H)
ncol, lab_w = len(sel), 0.075
cw, ch = (1 - lab_w) / ncol, 0.5
for c, i in enumerate(sel):
    m = final_mask(i)
    r0, r1 = render_mask(X_init, i), render_mask(X_dr, i)
    ys, xs = np.nonzero(m | r1)
    car = cw * PANEL_W / (ch * PANEL_H)
    hh = 1.2 * max(np.ptp(ys), np.ptp(xs) / car)
    cbox = crop_box(xs.mean(), ys.mean(), hh, car)
    for rr, (rm, col) in enumerate([(r0, INIT_C), (r1, DR_C)]):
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
ys, xs = np.nonzero(r1)
fig = new_fig(PANEL_W, PANEL_H); ax = axes(fig, (0, 0, 1, 1))
show(ax, blend(rgb(ti), r1, DR_C, 0.5), crop_box(xs.mean(), ys.mean() + 40, 720, AR))
contour(ax, r1, DR_C, 0.8)
tag(ax, f"held-out frame {fa.test_frame}")
save(fig, "pipeline_output")


# ══ Page 7: kinematic chain (dVRK manual SVG -> PDF, made by make_fig_chain.py) ═══
chain_pdf = os.path.join(FIGS, "src", "chain.pdf")
if not os.path.exists(chain_pdf):
    raise SystemExit(f"{chain_pdf} missing -- run make_fig_chain.py first")
pages.append(("chain", chain_pdf)); print(f"page {len(pages):2d}: chain (from {chain_pdf})")


# ══ Page 8: manual alignment interface ═════════════════════════════════════════
# gui_big: window at ~1:1 image scale (status text and overlay at native resolution); gui_small: narrow window,
# so the Qt slider labels are large relative to the slider panel. Crops (pixel boxes) found by inspection.
big = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "gui_big.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
small = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "gui_small.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
B_STATUS = (16, 112, 730, 244)       # status text block
B_TOOL = (560, 270, 1360, 700)       # projected instrument overlay
B_SLIDERS = (14, 512, 578, 728)      # Qt sliders (narrow window)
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


# ══ Page 9: generated mask vs hand segmentation (frame --mask-frame) ═══════════
sys.path.insert(0, os.path.expanduser("~/hand_eye_collection_scripts"))
import gt_segmentation_eval as seg
mb = {r["frame_id"]: r for r in run["mask_baseline"]["frames"]}[fa.mask_frame]
mi = by_id[fa.mask_frame]
ann = seg.load_annotations(run["mask_baseline"]["hand_segmentation_dir"])
hand = cv2.imread(os.path.join(run["mask_baseline"]["hand_segmentation_dir"],
                               ann["frames"][str(fa.mask_frame)]["mask"]), cv2.IMREAD_GRAYSCALE) > 127
gen = final_mask(mi)
v = valid_map(frames[mi], X_dr) > 0.5
model = seg.ClevisModel(os.path.join(args.model_root, "joint.stl"))
fm = {k: seg.render_silhouette(model, np.array(mb[f"pose_{k}_fit"]), frames[mi]["K3"], (img_W, img_H)) > 127
      for k in ("hand", "auto")}
x0, y0, x1, y1 = seg.crop_window([hand, gen, fm["hand"], fm["auto"]], (img_W, img_H))
# square-ish crop, same for both panels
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
axL = axes(fig, (0, (leg_h) / H, pw / W, pw / H))
axR = axes(fig, ((pw + 0.06) / W, (leg_h) / H, pw / W, pw / H))
show(axL, p_iou, mbox)
show(axR, rgb(mi), mbox)
for msk, col, lw, ls in [(gen, (1, 0, 0), 0.8, "-"), (fm["auto"], (1, 0, 1), 0.8, "-"),
                         (fm["hand"], (0, 1, 1), 0.8, "-"), (hand, (0, 0.85, 0), 0.8, "--")]:
    contour(axR, msk, col, lw, ls)
for ax, L in ((axL, "(a) mask overlap"), (axR, "(b) best-fit clevis poses")):
    ax.text(0.5, 1.0 + 0.03 / pw, L, transform=ax.transAxes, fontsize=FS_LAB, ha="center", va="bottom")
kw = dict(fontsize=FS_TAG, frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.2, borderaxespad=0)
axL.legend(handles=[Patch(color=(1, 0.86, 0), label="overlap"), Patch(color=(1, 0, 0), label="generated only"),
                    Patch(color=(0, 0.78, 0), label="hand-drawn only"),
                    Patch(color=(0.3, 0.3, 0.3), label="excluded from loss")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
axR.legend(handles=[Line2D([], [], color=(1, 0, 0), lw=1, label="generated mask"),
                    Line2D([], [], color=(0, 0.85, 0), lw=1, ls="--", label="hand-drawn mask"),
                    Line2D([], [], color=(1, 0, 1), lw=1, label="fit to generated"),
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
             f"{name}:  {met['trans_err_mm']:.2f} mm,  {met['rot_err_deg']:.2f}\u00b0"
             f",  IoU {met['iou_vs_gt']:.3f}", fontsize=FS_LAB, ha="center", va="center")
    y -= ph
    for c, (key, X_, cc) in enumerate([("gt", X_gt, GT_C), (name, X, col)]):
        ax = axes(fig, (c * (pw + 0.05) / W, y / H, pw / W, ph / H))
        show(ax, blend(rgb(qi), sil[key], cc, 0.5), qbox)
        contour(ax, sil[key], cc, 0.6)
        draw_axes(ax, frame_poses_np(X_, frames[qi])[0], frames[qi]["K3"])
save(fig, "qualitative")


# ══ Page 11: reference calibration vs hand segmentation (old Fig. 2) ═══════════
# Taken from "ISMR Template and Figures.pdf" (its Figure 2, extracted with pdfimages into figures/src/ref_valid_*.png):
# gt_segmentation_eval.py deletes its images and masks after writing its report, so the panels cannot be rebuilt.
# The legends baked into the bottom-right corners are cropped off and redrawn as vector text below the panels.
ra = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "ref_valid_a.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
rb = cv2.cvtColor(cv2.imread(os.path.join(FIGS, "src", "ref_valid_b.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
CUT_Y = 448                                       # above the baked-in legends
cw_ = min(ra.shape[1], rb.shape[1])
W = fa.columnwidth_in
pw = (W - 0.06) / 2
ph = pw * CUT_Y / cw_
leg_h = 0.30
H = ph + leg_h + 0.17
fig = new_fig(W, H)
axL = axes(fig, (0, leg_h / H, pw / W, ph / H))
axR = axes(fig, ((pw + 0.06) / W, leg_h / H, pw / W, ph / H))
show(axL, ra, (0, 0, cw_, CUT_Y))
show(axR, rb, (0, 0, cw_, CUT_Y))
for ax, L in ((axL, "(a) silhouette overlap"), (axR, "(b) best-fit clevis pose")):
    ax.text(0.5, 1.0 + 0.03 / ph, L, transform=ax.transAxes, fontsize=FS_LAB, ha="center", va="bottom")
axL.legend(handles=[Patch(color=(1, 0.86, 0), label="overlap"), Patch(color=(1, 0, 0), label="reference only"),
                    Patch(color=(0, 0.78, 0), label="hand-drawn only")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
axR.legend(handles=[Line2D([], [], color=(1, 0, 0), lw=1, label="reference"),
                    Line2D([], [], color=(0, 1, 1), lw=1, label="best fit to drawn"),
                    Line2D([], [], color=(0, 0.78, 0), lw=1, label="hand-drawn")],
           loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, columnspacing=0.8, **kw)
save(fig, "ref_valid")


# ══ Assemble ══════════════════════════════════════════════════════════════════
subprocess.run(["pdfunite"] + [p for _, p in pages] + [fa.out], check=True)
with open(os.path.splitext(fa.out)[0] + "_pages.txt", "w") as fh:
    for k, (n, _) in enumerate(pages, 1):
        fh.write(f"{k}\t{n}\n")
print(f"wrote {fa.out} ({len(pages)} pages)")
