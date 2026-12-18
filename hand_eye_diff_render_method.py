"""
hand_eye_diff_render_method.py -- which INITIAL MASK (and initial pose) should start the markerless
differentiable-rendering hand-eye calibration?

hand_eye_diff_render_comparison.py starts its DR passes from a tool mask per frame and an initial calibration
(cam_raw_T_base) obtained from those masks. This script generates that start with several methods on the same
frames and scores each against the ground truth, so the most reliable one can be chosen.

INPUTS a method may use -- what the marker-based hand-eye calibration (camera_registration.py) has access to,
minus the marker itself:
  * the rectified stereo pair: the reference camera's image (--camera, default left) and the other one,
  * the camera calibration (stereo rectification: K, R, P of both cameras),
  * the PSM kinematics (base_T_gripper, base_T_shaft_end),
  * the setup-joint / ECM kinematics (calibration_variants.json records' kinematic_chain.ecm_tip_T_gripper and
    meta.cam_T_ecm_tip -- the dVRK's own, uncalibrated, camera <- PSM chain),
  * the clevis CAD model (joint.stl).
Never read by a method: any hand-eye calibration (cam_T_base pre/post alignment, cam_T_* / variants other than
'kinematic'), or any annotation. The ground truth (post-alignment calibration) is loaded only to SCORE.

METHODS (each -> a mask per frame + an initial calibration). Default: the prior-free ones -- they assume nothing
about the background, the framing or where the tool enters the image, only that the gripper is in view:
  suj_render           the clevis silhouette rendered at the setup-joint (kinematic) calibration.
  suj_grabcut          GrabCut seeded at the setup-joint calibration (the comparison's estimate-seeded GrabCut).
  suj_stereo_render    the setup-joint calibration corrected by STEREO-KINEMATIC REGISTRATION (below), clevis
                       silhouette rendered at it.
  suj_stereo_grabcut   GrabCut seeded at that corrected calibration.
  sam2_suj             SAM 2 (sam2_masks.py, `sam2` conda env), image mode, prompted per frame with the box of
                       the clevis silhouette rendered at the setup-joint calibration + a positive point at the
                       projected clevis centre. SAM decides the boundary from the pixels; the pose only says
                       which object.
  sam2_suj_stereo      the same, prompted from the stereo-kinematic registration (= the comparison's default).
  sam2_suj_stereo_video  SAM 2 video mode over the frames in order, every frame prompted as above.
  Ablations of the registration score (each prompts SAM 2 exactly like sam2_suj_stereo):
  sam2_suj_stereo_metal     depth agreement weighted by the pixel looking metallic (the earlier score).
  sam2_suj_stereo_onesided  without the free-space term (REG_FREE_LAMBDA = 0).
SCENE-PRIOR BASELINES (only with --baselines or named in --methods) -- they rest on framing / background
heuristics (the tip is the near+metallic blob end away from the image border; a board plane behind the tool):
  stereo_box@06f8977   hand_eye_diff_render_comparison.py as committed 2026-11-04 (the version run1-run4 came
                       from): stereo tool box -> box GrabCut -> PnP of mask centroids. Run from git; reported as
                       failed when it does not execute.
  stereo_box@b0ab876   the same as committed 2026-11-20 (adds the board-plane penalty).
  stereo_box@current   the working copy's --init stereo_box (adds the PnP / GrabCut fallbacks).
  sam2_box             SAM 2 prompted with the stereo tip box + up to 3 positive near & metallic points;
                       initial calibration = PnP of the mask centroids.
  sam2_box_nearclip    the same, clipped to the stereo near region and the box (+BOX_CLIP_PX).
With --dr, SAM 2 methods re-make masks (when the schedule re-seeds) with SAM 2 prompted from the current DR
estimate (sam2_box*: clipped like their first masks), the others with the comparison's estimate-seeded GrabCut.

STEREO-KINEMATIC REGISTRATION (the comparison's own function): one rigid correction of the setup-joint
calibration, shared by all frames (the SUJ error is a camera <- base error, the same in every frame), chosen so
the clevis -- placed in each frame by the PSM kinematics -- lands where the stereo pair sees the tool. Score:
CAD points whose predicted disparity (fx * baseline / depth) matches the SGBM disparity, minus free-space probes
just outside the projected clevis hull (shaft side excluded, from the kinematic pin -> RCM axis) that the stereo
sees occupied at the clevis' depth. Seeded random search around the SUJ calibration + local refinement.

With --dr METHOD[:SCHEDULE[:START]] ... (default sam2_suj_stereo:frozen): SCHEDULE = frozen (the first masks are
the target of every pass; only the jaw/shaft ignore zones follow the estimate -- the comparison's default),
reseed (masks re-made from the estimate every pass after the first), gated (re-seed in passes 2-3 only, a new
mask accepted only if its IoU with the first mask >= 0.5 and, when a near map exists, >= 80% of it is near).
START = init (the method's initial calibration; default) or gt (DIAGNOSTIC: start at the ground truth -- if DR
drifts away from it, the masks / loop are at fault, not the init). The DR passes are the comparison's loop
(outlier rejection + refit), scored on the held-out frames.

ROBUSTNESS TESTS (use sam2_suj_stereo):
  --sweep N         prompt-perturbation sweep: N poses at a fixed distance (--sweep-rot-deg about the tool pivot
                    + --sweep-trans-mm, random seeded directions) from the registration; each prompts SAM 2 and
                    starts DR (frozen). Reports mask IoU vs the unperturbed masks and vs the ground truth, and the
                    held-out DR error (a) from the perturbed masks + perturbed start, (b) from the unperturbed masks
                    + perturbed start -- separating prompt sensitivity from start sensitivity.
  --reg-seeds K     the registration rerun with K further random seeds: spread of the resulting poses.

FULL REPORT (--report METHOD[:SCHEDULE], default sam2_suj_stereo:frozen): the method's initial calibration + masks
are handed to hand_eye_diff_render_comparison.py --init-from, which runs its DR passes and writes its complete report
(DR-only front pages, held-out tables, overlays, SurgRIPE metrics, run times) INCLUDING the mask evaluation against
the manual segmentations in <root>/hand_segmentation[_<camera>]/ -- frames without one open the drawing window
(gt_segmentation_eval.py's Annotator) unless --no-annotate; drawings are shared with the comparison script.
Outputs: <eval-dir>/initial_mask_methods_<tag>_<dataset>[_<camera>]_<method>_<schedule>.pdf/.json and
..._mask_vs_segmentation.pdf. The mask evaluation uses --seg-frames (default 10) evenly spaced fit frames; it runs by default.

UNBIASED BY CONSTRUCTION: every method sees the same training frames (all frames before the last --test-frames,
default 5) and only the inputs
above; the ground truth is loaded after all masks / initial calibrations are made and used only to score (and as
the labelled :gt diagnostic start). DR results are scored on held-out frames no method opened. All random choices
are seeded (--seed), so reruns are identical.

SCORES (vs the ground truth): IoU of the mask with the ground-truth clevis silhouette, the same IoU restricted to
the pixels the DR loss uses (valid_map at the ground truth), mask-centroid error, empty/failed frames, and the
initial calibration's error (mean clevis displacement, rotation). Report:
Eval_Results_DiffRender_HandEye/initial_mask_methods_<tag>_<dataset>[_<camera>].pdf/.json; masks:
<root>/hand_eye_diff_render_method[_<camera>]/<method>/mask-XXXX.png.

  python hand_eye_diff_render_method.py --hand-eye-root ~/MarkerlessCalibDatasets/newruns/run1.3/gt_hand_eye_dataset
  python hand_eye_diff_render_method.py --hand-eye-root ~/MarkerlessCalibDatasets/newruns/run1.1/gt_hand_eye_dataset
  python hand_eye_diff_render_method.py --hand-eye-root ... --sweep 6 --reg-seeds 4
  python hand_eye_diff_render_method.py --hand-eye-root ... --baselines --dr sam2_suj_stereo:frozen stereo_box@current:reseed
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import datetime
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, "hand_eye_diff_render_comparison.py")
LEGACY_COMMITS = ("06f8977", "b0ab876")
PRIOR_FREE = ["suj_render", "suj_grabcut", "suj_stereo_render", "suj_stereo_grabcut", "sam2_suj", "sam2_suj_stereo",
              "sam2_suj_stereo_video", "sam2_suj_stereo_metal", "sam2_suj_stereo_onesided"]
BASELINES = [f"stereo_box@{c}" for c in LEGACY_COMMITS] + ["stereo_box@current", "sam2_box", "sam2_box_nearclip"]
ALL_METHODS = BASELINES + PRIOR_FREE
REG_VARIANTS = {"sam2_suj_stereo_metal": dict(appearance="metal"), "sam2_suj_stereo_onesided": dict(free_lambda=0.0)}
SCHEDULES = ("reseed", "frozen", "gated")

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--hand-eye-root", required=True, help="image_generation_gt_hand_eye.py dataset directory")
ap.add_argument("--camera", choices=("left", "right"), default="left", help="reference camera (default: left)")
ap.add_argument("--methods", nargs="*", default=None, help=f"subset of {ALL_METHODS} (default: the prior-free ones)")
ap.add_argument("--baselines", action="store_true", help="also run the scene-prior baselines (stereo_box@*, sam2_box*)")
ap.add_argument("--test-frames", type=int, default=5,
                help="the LAST this many frames are held out (the only frames the DR results are scored on); the "
                     "masks / initial calibrations / DR use all the frames before them, as the comparison does")
ap.add_argument("--train-frac", type=float, default=None, help="instead of --test-frames: fraction of frames to fit on")
ap.add_argument("--eval-frames", type=int, default=0,
                help="use only this many of the training frames, evenly spaced, for a quick test (default 0 = all)")
ap.add_argument("--seg-frames", type=int, default=10,
                help="--report mask evaluation: this many fit frames (evenly spaced) compared with manual segmentations")
ap.add_argument("--eval-dir", default=os.path.join(HERE, "..", "Eval_Results_DiffRender_HandEye"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=None, help="report name tag (default: the dataset's parent folder, e.g. run1.3)")
ap.add_argument("--dr", nargs="*", default=["sam2_suj_stereo:frozen"],
                help="METHOD[:frozen|reseed|gated[:init|gt]] -- run the comparison's DR pass loop from these "
                     "methods' starts, scored on the held-out frames (default: sam2_suj_stereo:frozen)")
ap.add_argument("--sweep", type=int, default=0, help="prompt-perturbation sweep: number of perturbed poses")
ap.add_argument("--sweep-rot-deg", type=float, default=10.0, help="... rotation of each perturbation (about the pivot)")
ap.add_argument("--sweep-trans-mm", type=float, default=10.0, help="... translation of each perturbation")
ap.add_argument("--reg-seeds", type=int, default=0, help="rerun the registration this many times (it is deterministic now: a reproducibility check)")
ap.add_argument("--report", nargs="*", default=["sam2_suj_stereo:frozen"],
                help="METHOD[:SCHEDULE] -- also write hand_eye_diff_render_comparison.py's full report (DR-only pages, "
                     "held-out tables, overlays, mask evaluation vs the manual segmentations) for these methods' "
                     "starts; 'none' to skip (default: sam2_suj_stereo:frozen)")
ap.add_argument("--no-annotate", action="store_true",
                help="mask evaluation: don't open the drawing window for frames without a manual segmentation")
ap.add_argument("--no-mask-baseline", action="store_true", help="skip the mask evaluation in the --report run")
ap.add_argument("--mask-passes", type=int, default=4)
ap.add_argument("--sam2-python", default=os.path.expanduser("~/miniconda3/envs/sam2/bin/python"))
ap.add_argument("--sam2-checkpoint", default=os.path.expanduser("~/sam2_checkpoints/sam2.1_hiera_small.pt"))
ap.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
ap.add_argument("--sam2-box-pad", type=float, default=0.15, help="prompt box = rendered silhouette bbox grown by this")
ap.add_argument("--reg-appearance", choices=("none", "metal"), default="none",
                help="registration score: stereo depth agreement alone (default) or weighted by looking metallic")
ma = ap.parse_args()
REPORT_SPECS = []
for spec in [] if ma.report in ([], ["none"]) else ma.report:
    m, _, sch = spec.partition(":")
    sch = sch or "frozen"
    if sch not in ("frozen", "reseed", "gated"):
        raise SystemExit(f"bad --report spec {spec}: METHOD[:frozen|reseed|gated]")
    REPORT_SPECS.append((m, sch))
if ma.methods is None:
    ma.methods = (BASELINES if ma.baselines else []) + list(PRIOR_FREE)
if (ma.sweep or ma.reg_seeds) and "sam2_suj_stereo" not in ma.methods:
    ma.methods.append("sam2_suj_stereo")
DR_SPECS = []
for spec in ma.dr:
    parts = spec.split(":")
    m, sch, st = parts[0], (parts[1] if len(parts) > 1 else "frozen"), (parts[2] if len(parts) > 2 else "init")
    if sch not in SCHEDULES or st not in ("init", "gt"):
        raise SystemExit(f"bad --dr spec {spec}: METHOD[:{'|'.join(SCHEDULES)}[:init|gt]]")
    DR_SPECS.append((m, sch, st))
    if m not in ma.methods:
        ma.methods.append(m)
for m, _ in REPORT_SPECS:
    if m not in ma.methods:
        ma.methods.append(m)
for m in ma.methods:
    if m not in ALL_METHODS:
        raise SystemExit(f"unknown method {m}; choose from {ALL_METHODS}")

ROOT = os.path.abspath(os.path.expanduser(ma.hand_eye_root))
SPLIT_ARGS = (["--train-frac", str(ma.train_frac)] if ma.train_frac is not None else ["--test-frames", str(ma.test_frames)])

# ── the comparison script's definitions (data loading, renderer, GrabCut, stereo, PnP) -- its main block is not run
def load_defs(src, argv, label):
    src = src[:src.index("# ══ Main: markerless calibration")]
    old_argv = sys.argv
    sys.argv = [CMP] + argv
    sys.path.insert(0, HERE)
    G = dict(__file__=CMP, __name__=f"defs_{label}")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, f"{CMP}@{label}", "exec"), G)
    finally:
        sys.argv = old_argv
    return G


with open(os.path.join(ROOT, "calibration_variants.json")) as fh:
    _vmeta = json.load(fh)["meta"]
DATASET_CAMERA = _vmeta.get("reference_camera", "right")
SUFFIX = "" if ma.camera == DATASET_CAMERA else f"_{ma.camera}"
OUT = os.path.join(ROOT, "hand_eye_diff_render_method" + SUFFIX)
os.makedirs(OUT, exist_ok=True)
C = load_defs(open(CMP).read(), ["--hand-eye-root", ROOT, "--camera", ma.camera, "--out-dir", OUT,
                                 "--eval-dir", OUT] + SPLIT_ARGS, "current")
globals().update({k: v for k, v in C.items() if not k.startswith("__")})   # frames, render_mask, grabcut_mask, ...

import numpy as np
import cv2
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

rng = np.random.default_rng(ma.seed)
ALL = list(range(N))
n_train = min(N - 1, max(3, int(round(ma.train_frac * N)) if ma.train_frac is not None else N - ma.test_frames))
TRAIN, TEST = ALL[:n_train], ALL[n_train:]
if 0 < ma.eval_frames < len(TRAIN):
    # picked from the evenly spaced 10-frame grid the comparison's mask evaluation draws manual segmentations on
    # (hand_segmentation/), so every evaluated frame can have one; depends only on the frame count
    _grid = [TRAIN[k] for k in np.unique(np.round(np.linspace(0, len(TRAIN) - 1, min(10, len(TRAIN)))).astype(int))]
    TRAIN = [_grid[k] for k in np.unique(np.round(np.linspace(0, len(_grid) - 1, min(ma.eval_frames, len(_grid))))
                                         .astype(int))]
print(f"Dataset {ROOT}: {N} frames, reference camera {CAMERA} (dataset recorded against {DATASET_CAMERA}); "
      f"initial calibrations from frames {[frames[i]['frame_id'] for i in TRAIN]}")
images = {i: cv2.imread(frames[i]["img_path"]) for i in ALL}
others = {i: cv2.imread(frames[i]["other_path"]) for i in ALL}


# ── setup-joint calibration + stereo-kinematic registration: the comparison script's own functions ──────────
C["images"], C["others"] = images, others          # its stereo_maps() reads these globals


def suj_calibration():
    return C["suj_calibration"](TRAIN)


_reg_cache = {}


def registration(appearance=None, free_lambda=None, seed=None):
    """The comparison's stereo-kinematic registration of the SUJ calibration on the training frames (its default
    score unless an ablation overrides the appearance weighting / free-space weight), cached per variant."""
    app = appearance or ma.reg_appearance
    lam = C["REG_FREE_LAMBDA"] if free_lambda is None else free_lambda
    seed = ma.seed if seed is None else seed
    key = (app, lam, seed)
    if key not in _reg_cache:
        old = C["REG_FREE_LAMBDA"]
        C["REG_FREE_LAMBDA"] = lam
        try:
            X, info = C["stereo_kinematic_registration"](X_suj, TRAIN, seed=seed, appearance=app)
        finally:
            C["REG_FREE_LAMBDA"] = old
        info.update(score_suj=info["score_start"], free_lambda=lam, seed=seed)
        _reg_cache[key] = (X, info)
    return _reg_cache[key]


# ── legacy / current stereo-box pipeline ─────────────────────────────────────────────────────────────────────
def stereo_box_method(label):
    if label == "current":
        G = C
    else:
        src = subprocess.run(["git", "-C", HERE, "show", f"{label}:hand_eye_diff_render_comparison.py"],
                             capture_output=True, text=True, check=True).stdout
        # the old scripts read the right-camera fields; their functions are then pointed at this run's frames
        G = load_defs(src, ["--hand-eye-root", ROOT, "--out-dir", OUT, "--eval-dir", OUT], label)
        G.update(frames=frames, N=N, RECT=RECT, img_W=img_W, img_H=img_H,
                 _RIGHT_IS_LEFT=_REF_IS_LEFT, BASELINE_MM=BASELINE_MM)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        res = G["stereo_boxes"]([images[i] for i in TRAIN], [others[i] for i in TRAIN])
        boxes, nears = res[0], res[1]
        masks = {}
        for k, i in enumerate(TRAIN):
            if boxes[k] is not None:
                m = G["box_grabcut"](images[i], boxes[k], nears[k])
                if m.sum() > 0:
                    masks[i] = m
        use = sorted(masks)
        if len(use) < 4:
            raise RuntimeError(f"only {len(use)} frames got a stereo-box mask (PnP needs 4)")
        X = G["pnp_init"](use, [masks.get(i) for i in range(N)])
    notes = [l for l in log.getvalue().splitlines() if "PnP" in l or "using" in l]
    return masks, X, dict(notes=notes, boxes={i: boxes[k] for k, i in enumerate(TRAIN) if boxes[k] is not None},
                          nears={i: nears[k] for k, i in enumerate(TRAIN) if boxes[k] is not None})


def sam2_prompt(X, i):
    """Box of the clevis silhouette rendered under X (grown by --sam2-box-pad, clipped to the image) + the projected
    clevis centre as a positive point when it is inside. None when the silhouette is off-image."""
    sil = render_mask(X, i)
    if not sil.any():
        return None
    ys, xs = np.nonzero(sil)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    p = ma.sam2_box_pad * max(x1 - x0, y1 - y0)
    box = [float(max(0, x0 - p)), float(max(0, y0 - p)), float(min(img_W - 1, x1 + p)), float(min(img_H - 1, y1 + p))]
    T = frame_poses_np(X, frames[i])[0]
    c = T[:3, :3] @ SPHERE_C_NP + T[:3, 3]
    uv = frames[i]["K3"] @ c
    uv = uv[:2] / uv[2]
    pos = [[float(uv[0]), float(uv[1])]] if c[2] > 0 and 0 <= uv[0] < img_W and 0 <= uv[1] < img_H else []
    return dict(box=box, pos=pos, neg=[])


_sam2_calls = [0]


def run_sam2(X, mode, sel, tag):
    """{frame index: uint8 0/1 mask} from SAM 2 prompted from calibration X (subprocess in the sam2 env)."""
    return run_sam2_prompts({i: sam2_prompt(X, i) for i in sel}, mode, sel, tag)


def box_prompt(box, near, img):
    """Stereo tip box + up to 3 positive points on near & metallic pixels inside it (farthest-point spread)."""
    x0, y0, x1, y1 = box
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    cand = (near[y0:y1, x0:x1] > 0) & (hsv[..., 1] < METAL_MAX_SAT) & (hsv[..., 2] > METAL_MIN_VAL)
    cand = cv2.erode(cand.astype(np.uint8), disk(6)) > 0
    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        pos = [[(x0 + x1) / 2.0, (y0 + y1) / 2.0]]
    else:
        pts = np.c_[xs + x0, ys + y0].astype(np.float64)
        sel = [int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1)))]
        for _ in range(2):
            dmin = np.min(np.linalg.norm(pts[:, None] - pts[sel][None], axis=2), axis=1)
            if dmin.max() < 20:
                break
            sel.append(int(np.argmax(dmin)))
        pos = pts[sel].tolist()
    return dict(box=[float(v) for v in box], pos=pos, neg=[])


def run_sam2_prompts(prompts, mode, sel, tag):
    jobs = []
    for i in sel:
        pr = prompts.get(i)
        jobs.append(dict(id=int(frames[i]["frame_id"]), image=os.path.abspath(frames[i]["img_path"]),
                         prompt=pr is not None, **(pr or dict(box=None, pos=[], neg=[]))))
    if not any(j["prompt"] for j in jobs):
        raise RuntimeError("no frame has a prompt (prompting pose off-image everywhere)")
    if mode == "image":
        jobs = [j for j in jobs if j["prompt"]]
    _sam2_calls[0] += 1
    d = os.path.join(OUT, "_sam2", f"{tag}_{_sam2_calls[0]:02d}")
    os.makedirs(d, exist_ok=True)
    job_path = os.path.join(d, "job.json")
    json.dump(dict(checkpoint=ma.sam2_checkpoint, config=ma.sam2_config, mode=mode, frames=jobs), open(job_path, "w"))
    r = subprocess.run([ma.sam2_python, os.path.join(HERE, "sam2_masks.py"), "--job", job_path, "--out", d],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"sam2_masks.py failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    by_fid = {frames[i]["frame_id"]: i for i in sel}
    masks = {}
    for j in jobs:
        m = cv2.imread(os.path.join(d, f"mask-{j['id']:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.any():
            masks[by_fid[j["id"]]] = (m > 127).astype(np.uint8)
    return masks


def seeded_grabcut(X):
    masks = {}
    for i in TRAIN:
        try:
            m = grabcut_mask(images[i], frames[i], X)
        except cv2.error:
            m = None
        if m is not None and m.any():
            masks[i] = m
    return masks


# ── run the methods ──────────────────────────────────────────────────────────────────────────────────────────
X_suj = suj_calibration()
X_reg, reg_info = None, None
results = {}
for name in ma.methods:
    t0 = time.perf_counter()
    info = {}
    try:
        if name.startswith("stereo_box@"):
            masks, X, info = stereo_box_method(name.split("@")[1])
        elif name == "suj_render":
            masks, X = {i: render_mask(X_suj, i).astype(np.uint8) for i in TRAIN}, X_suj
        elif name == "suj_grabcut":
            masks, X = seeded_grabcut(X_suj), X_suj
        elif name == "sam2_suj":
            masks, X = run_sam2(X_suj, "image", TRAIN, name), X_suj
        elif name in ("sam2_box", "sam2_box_nearclip"):
            if "stereo_box@current" not in results or not results["stereo_box@current"]["ok"]:
                raise RuntimeError("needs stereo_box@current (run it first in --methods)")
            sb = results["stereo_box@current"]["info"]
            bx, nr = sb["boxes"], sb["nears"]
            masks = run_sam2_prompts({i: box_prompt(bx[i], nr[i], images[i]) for i in bx}, "image", sorted(bx), name)
            if name.endswith("nearclip"):
                masks = {i: m * nr[i] * box_region(bx[i], BOX_CLIP_PX) for i, m in masks.items()}
                masks = {i: m for i, m in masks.items() if m.any()}
            if len(masks) < 4:
                raise RuntimeError(f"only {len(masks)} SAM masks (PnP needs 4)")
            with contextlib.redirect_stdout(io.StringIO()):
                X = pnp_init(sorted(masks), [masks.get(i) for i in range(N)])
            info = dict(boxes=bx, nears=nr)
        else:
            X, info = registration(**REG_VARIANTS.get(name, {}))
            info = dict(info)
            if name not in REG_VARIANTS:
                X_reg, reg_info = X, info
            if name == "suj_stereo_render":
                masks = {i: render_mask(X, i).astype(np.uint8) for i in TRAIN}
            elif name == "suj_stereo_grabcut":
                masks = seeded_grabcut(X)
            else:
                masks = run_sam2(X, "video" if name.endswith("_video") else "image", TRAIN, name)
        results[name] = dict(masks=masks, X=X, info=info, ok=True)
    except Exception as e:                                       # a method that does not execute is a result
        results[name] = dict(masks={}, X=None, info=dict(error=f"{type(e).__name__}: {e}",
                                                          trace=traceback.format_exc()[-1500:]), ok=False)
    results[name]["runtime_s"] = time.perf_counter() - t0
    print(f"  {name:22s} {'ok' if results[name]['ok'] else 'FAILED: ' + results[name]['info']['error']}"
          f"  ({results[name]['runtime_s']:.1f}s)")

# ── DR passes from a method's start (the comparison's pass loop) ─────────────────────────────────────────────
def mask_box(m, pad_frac=0.25):
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    p = int(pad_frac * max(x1 - x0, y1 - y0))
    return [int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(img_W, x1 + p)), int(min(img_H, y1 + p))]


def mask_iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def dr_from(name, schedule="frozen", start="init", r=None, X_start=None):
    """The comparison's DR pass loop from method `name`'s masks (or the result dict r), with the given re-seeding
    schedule, starting at the method's calibration, the ground truth (start='gt') or X_start."""
    r = results[name] if r is None else r
    nears = r["info"].get("nears")
    use = sorted(r["masks"])
    boxes = r["info"].get("boxes") or {i: mask_box(r["masks"][i]) for i in use}
    use = [i for i in use if i in boxes]
    lut = edge_profile_table(frames[0]["K3"])
    X = (X_start if X_start is not None else X_gt if start == "gt" else r["X"]).copy()
    first = [r["masks"].get(i) for i in range(N)]
    masks = list(first)
    accepted = []
    t_start = time.time()

    def reseed(X):
        if name.startswith("sam2"):
            try:
                new = run_sam2(X, "video" if name.endswith("_video") else "image", use, f"{name}_{schedule}")
            except RuntimeError:
                new = {}
            if name == "sam2_box_nearclip":
                new = {i: m * nears[i] * box_region(boxes[i], BOX_CLIP_PX) for i, m in new.items()}
            return new
        new = {}
        for i in use:
            try:
                new[i] = grabcut_mask(images[i], frames[i], X, box=boxes[i]) * box_region(boxes[i], BOX_CLIP_PX)
            except cv2.error:
                pass
        return new

    for pas in range(ma.mask_passes):
        if pas > 0 and (schedule == "reseed" or (schedule == "gated" and pas <= 2)):
            new, prev = reseed(X), masks
            masks = [None] * N
            for i in use:
                m = new.get(i)
                ok = m is not None and m.any()
                if ok and schedule == "gated":
                    ok = mask_iou(m, first[i]) >= 0.5 and (nears is None or (m > 0)[nears[i] > 0].sum() >= 0.8 * (m > 0).sum())
                    accepted.append(bool(ok))
                masks[i] = m if ok else (first[i] if schedule == "gated" else prev[i])
        valid = [None] * N
        for i in use:
            valid[i] = valid_map(frames[i], X)
        with contextlib.redirect_stdout(io.StringIO()):
            X = fit_shared(use, X, masks, valid, lut, desc=f"{name} pass {pas + 1}")
    ref = first if schedule in ("frozen", "gated") else masks       # outlier check against the frozen target
    ious = {i: iou_valid(i, X, ref, valid) for i in use}
    thr = max(OUTLIER_IOU, float(np.median(list(ious.values()))) - OUTLIER_IOU_DROP)
    inl = [i for i in use if ious[i] >= thr]
    if 3 <= len(inl) < len(use):
        with contextlib.redirect_stdout(io.StringIO()):
            X = fit_shared(inl, X, masks, valid, lut, desc=f"{name} inliers")
    extra = dict(gated_accept_rate=float(np.mean(accepted)) if accepted else None, n_frames=len(use),
                 n_inliers=len(inl) if 3 <= len(inl) else len(use))
    return X, time.time() - t_start, float(np.mean(list(ious.values()))), extra


# ── scoring (the ground truth is read only here) ──────────────────────────────────────────────────────────────
X_gt = raw_T_raw(CAMERA, DATASET_CAMERA) @ to_mm(_vmeta["cam_T_base_post_alignment"])
gt_sil = {i: render_mask(X_gt, i) for i in TRAIN}
gt_valid = {i: valid_map(frames[i], X_gt) > 0 for i in TRAIN}
summary = []
for name, r in results.items():
    rows = []
    for i in TRAIN:
        m = r["masks"].get(i)
        g = gt_sil[i]
        if m is None or not m.any() or not g.any():
            rows.append(dict(frame=frames[i]["frame_id"], empty=True, iou=0.0, iou_dr=0.0, centroid_px=None))
            continue
        m = m > 0
        vm = gt_valid[i]
        iou = float((m & g).sum() / (m | g).sum())
        iou_dr = float((m & g & vm).sum() / max(1, ((m | g) & vm).sum()))
        cm = np.array(np.nonzero(m)[::-1]).mean(1)
        cg = np.array(np.nonzero(g)[::-1]).mean(1)
        rows.append(dict(frame=frames[i]["frame_id"], empty=False, iou=iou, iou_dr=iou_dr,
                         centroid_px=float(np.linalg.norm(cm - cg))))
    s = dict(method=name, ok=r["ok"], runtime_s=r["runtime_s"],
             info={k: v for k, v in r["info"].items() if k not in ("boxes", "nears")},
             frames=rows,
             n_masks=sum(not x["empty"] for x in rows), n_frames=len(rows),
             mean_iou=float(np.mean([x["iou"] for x in rows])), mean_iou_dr=float(np.mean([x["iou_dr"] for x in rows])),
             median_centroid_px=(float(np.median([x["centroid_px"] for x in rows if x["centroid_px"] is not None]))
                                 if any(x["centroid_px"] is not None for x in rows) else None))
    if r["X"] is not None:
        d, rot = calib_change(r["X"], X_gt, ALL)
        s.update(init_clevis_mm=d, init_rot_deg=rot, cam_T_base_init=to_m(r["X"]).tolist())
    summary.append(s)

print(f"\n{'method':22s} {'masks':>7s} {'IoU':>6s} {'IoU(DR)':>8s} {'centroid':>9s} {'init mm':>8s} {'init deg':>9s} {'time':>6s}")
for s in summary:
    if not s["ok"]:
        print(f"{s['method']:22s}  FAILED  {s['info']['error'][:80]}")
        continue
    print(f"{s['method']:22s} {s['n_masks']:3d}/{s['n_frames']:<3d} {s['mean_iou']:6.3f} {s['mean_iou_dr']:8.3f} "
          f"{(s['median_centroid_px'] or float('nan')):7.0f}px {s.get('init_clevis_mm', float('nan')):8.1f} "
          f"{s.get('init_rot_deg', float('nan')):9.1f} {s['runtime_s']:5.0f}s")
d_suj, r_suj = calib_change(X_suj, X_gt, ALL)
dr_rows = []
for name, schedule, start in DR_SPECS:
    s = next(x for x in summary if x["method"] == name)
    if not s["ok"]:
        print(f"DR from {name}: method failed, nothing to start from")
        continue
    X0 = X_gt if start == "gt" else results[name]["X"]
    X_dr, t_dr, iou_fit, extra = dr_from(name, schedule, start)
    d0, r0 = calib_change(X0, X_gt, TEST)
    d1, r1 = calib_change(X_dr, X_gt, TEST)
    row = dict(method=name, schedule=schedule, start=start, held_out_frames=[frames[i]["frame_id"] for i in TEST],
               start_clevis_mm=d0, start_rot_deg=r0, dr_clevis_mm=d1, dr_rot_deg=r1, dr_runtime_s=t_dr,
               final_mean_valid_iou=iou_fit, cam_T_base_diff_render=to_m(X_dr).tolist(), **extra)
    dr_rows.append(row)
    print(f"DR {name:20s} {schedule:6s} from {start:4s}: held-out {d0:6.1f} mm / {r0:5.1f} deg -> "
          f"{d1:6.2f} mm / {r1:5.2f} deg  (IoU {iou_fit:.3f}, {t_dr:.0f}s"
          + (f", gate accept {extra['gated_accept_rate']:.2f}" if extra["gated_accept_rate"] is not None else "") + ")",
          flush=True)
d_mk, r_mk = calib_change(raw_T_raw(CAMERA, DATASET_CAMERA) @ to_mm(_vmeta["cam_T_base_pre_alignment"]), X_gt, TEST)
print(f"(marker-only hand-eye on the held-out frames: {d_mk:.2f} mm / {r_mk:.2f} deg)")
print(f"(setup-joint calibration alone: {d_suj:.1f} mm / {r_suj:.1f} deg"
      + (f"; stereo-kinematic registration: {reg_info}" if reg_info else "") + ")")

# ── robustness: prompt-perturbation sweep + registration seeds (generation never reads the ground truth) ─────
sweep_rows, seed_rows = [], []
base = results.get("sam2_suj_stereo")
if (ma.sweep or ma.reg_seeds) and not (base and base["ok"]):
    print("robustness tests skipped: sam2_suj_stereo did not run")
elif ma.sweep or ma.reg_seeds:
    X_base = base["X"]
    pivot = tool_pivot(X_base, TRAIN)
    srng = np.random.default_rng(ma.seed + 1)

    def mean_iou_with(masks, ref):
        return float(np.mean([mask_iou(masks[i], ref[i]) if (i in masks and i in ref) else 0.0 for i in TRAIN]))

    print(f"\nPrompt-perturbation sweep: {ma.sweep} poses at {ma.sweep_rot_deg:g} deg + {ma.sweep_trans_mm:g} mm "
          f"from the registration")
    for k in range(ma.sweep):
        ax_ = srng.normal(size=3)
        ax_ /= np.linalg.norm(ax_)
        tr_ = srng.normal(size=3)
        tr_ /= np.linalg.norm(tr_)
        Xp = correction_matrix(Rotation.from_rotvec(ax_ * np.radians(ma.sweep_rot_deg)).as_matrix(), pivot,
                               tr_ * ma.sweep_trans_mm) @ X_base
        d_b, r_b = calib_change(Xp, X_base, ALL)
        d_p, r_p = calib_change(Xp, X_gt, ALL)
        row = dict(k=k, vs_registration_mm=d_b, vs_registration_deg=r_b, prompt_clevis_mm=d_p, prompt_rot_deg=r_p)
        t0 = time.perf_counter()
        try:
            mp = run_sam2(Xp, "image", TRAIN, f"sweep{k:02d}")
            row.update(n_masks=len(mp), iou_vs_unperturbed=mean_iou_with(mp, base["masks"]),
                       iou_vs_gt=mean_iou_with(mp, {i: gt_sil[i] for i in TRAIN}))
            if len(mp) >= 3:
                Xa, _, _, _ = dr_from("sam2_suj_stereo", "frozen", r=dict(masks=mp, X=Xp, info={}), X_start=Xp)
                row["dr_perturbed_masks_mm"], row["dr_perturbed_masks_deg"] = calib_change(Xa, X_gt, TEST)
        except RuntimeError as e:
            row["error"] = str(e)
        Xb, _, _, _ = dr_from("sam2_suj_stereo", "frozen", X_start=Xp)
        row["dr_unperturbed_masks_mm"], row["dr_unperturbed_masks_deg"] = calib_change(Xb, X_gt, TEST)
        row["runtime_s"] = time.perf_counter() - t0
        sweep_rows.append(row)
        print(f"  sweep {k}: prompt {d_p:5.1f} mm / {r_p:4.1f} deg from GT; masks IoU vs unperturbed "
              f"{row.get('iou_vs_unperturbed', float('nan')):.2f}, vs GT {row.get('iou_vs_gt', float('nan')):.2f}; "
              f"DR held-out {row.get('dr_perturbed_masks_mm', float('nan')):.2f} mm / "
              f"{row.get('dr_perturbed_masks_deg', float('nan')):.2f} deg (unperturbed masks "
              f"{row['dr_unperturbed_masks_mm']:.2f} / {row['dr_unperturbed_masks_deg']:.2f})", flush=True)
    for sd in range(1, ma.reg_seeds + 1):
        Xs, si = registration(seed=ma.seed + sd)
        d_b, r_b = calib_change(Xs, X_base, ALL)
        d_g, r_g = calib_change(Xs, X_gt, ALL)
        seed_rows.append(dict(seed=ma.seed + sd, vs_seed0_mm=d_b, vs_seed0_deg=r_b, vs_gt_mm=d_g, vs_gt_deg=r_g,
                              score=si["score_best"]))
        print(f"  registration seed {ma.seed + sd}: {d_b:5.2f} mm / {r_b:5.2f} deg from seed {ma.seed}; "
              f"{d_g:5.1f} mm / {r_g:4.1f} deg from GT (score {si['score_best']:.3f})", flush=True)

# ── the run folder's calibration JSONs (marker / gt / diff_render), as kept for every run1.x ─────────────────
LIVE_REGISTRATION = os.path.expanduser("~/PSM1-registration-open-cv.json")


def write_calibration_jsons(J, out_dir):
    """PSM1-registration-open-cv.json (marker: the capture's pre-alignment calibration as base-frame),
    ...(gt).json (marker + 3D alignment: the live registration file when it is this capture's, else rebuilt from
    calibration_variants.json) and ...(diff_render).json (the report's diff-render result; marked FAILED with the
    reasons when the report's health check failed). Only for the dataset's own camera (the transforms differ)."""
    if CAMERA != DATASET_CAMERA:
        print(f"Calibration JSONs not written: run camera {CAMERA} != dataset camera {DATASET_CAMERA}")
        return None
    with open(os.path.join(ROOT, "calibration_variants.json")) as fh:
        meta = json.load(fh)["meta"]
    post, pre = np.array(meta["cam_T_base_post_alignment"]), np.array(meta["cam_T_base_pre_alignment"])
    ref = f"/jhu_dVRK/{CAMERA}_frame"
    live = None
    if os.path.exists(LIVE_REGISTRATION):
        with open(LIVE_REGISTRATION) as fh:
            L = json.load(fh)
        if np.allclose(np.array(L["base-frame"]["transform"]), post, atol=1e-9):
            live, ref = L, L["base-frame"].get("reference-frame", ref)
    paths = {k: os.path.join(out_dir, f"PSM1-registration-open-cv{s}.json")
             for k, s in (("marker", ""), ("gt", "(gt)"), ("diff_render", "(diff_render)"))}
    with open(paths["marker"], "w") as fh:
        fh.write('{\n"base-frame": ' + json.dumps({"reference-frame": ref, "transform": pre.tolist()}) + "\n}\n")
    # (gt): keep an existing file that already is this capture's (it may be the full live copy), else the live file
    # when it is this capture's, else rebuilt from calibration_variants.json -- base-frame, pre-alignment and the
    # alignment history are all recorded there (identical to the live file's; only pre-alignment.recorded_at is
    # taken from the last alignment's timestamp)
    gt_src = "kept"
    old_gt = None
    if os.path.exists(paths["gt"]):
        try:
            with open(paths["gt"]) as fh:
                old_gt = json.load(fh)
        except (OSError, ValueError):
            old_gt = None
    if not (old_gt and np.allclose(np.array(old_gt["base-frame"]["transform"]), post, atol=1e-9)
            and "alignment-history" in old_gt):
        hist = meta.get("alignment_history") or []
        gt = live if live is not None else {
            "base-frame": {"reference-frame": ref, "transform": post.tolist()},
            "pre-alignment": dict({"reference-frame": ref, "transform": pre.tolist()},
                                  **({"recorded_at": hist[-1]["timestamp"]} if hist and "timestamp" in hist[-1] else {})),
            "alignment-history": hist}
        gt_src = "live file" if live is not None else "rebuilt from calibration_variants.json"
        with open(paths["gt"], "w") as fh:
            json.dump(gt, fh)
    h = J.get("health") or {}
    src = dict(script="hand_eye_diff_render_method.py (--report via hand_eye_diff_render_comparison.py --init-from)",
               dataset=J["dataset"], generated=J["generated"], reference_camera=J["reference_camera"],
               train_frames=J["train_frames"], test_frames=J["test_frames"], health=h)
    if h and not h.get("ok", True):
        src["note"] = "FAILED health check: " + "; ".join(h.get("failures", []))
    with open(paths["diff_render"], "w") as fh:
        json.dump({"base-frame": {"reference-frame": ref, "transform": J["cam_T_base_diff_render"]}, "source": src}, fh)
    print(f"Calibration JSONs -> {out_dir}: marker, gt ({gt_src}), "
          f"diff_render{' [FAILED]' if 'note' in src else ''}")
    return paths


# ── the comparison's full report from a method's start (its --init-from; mask evaluation included) ───────────
TAG = ma.tag if ma.tag is not None else os.path.basename(os.path.dirname(ROOT))
stem = f"initial_mask_methods_{TAG + '_' if TAG else ''}{DATASET}{SUFFIX}"
report_rows = []
for name, schedule in REPORT_SPECS:
    r = results.get(name)
    if not (r and r["ok"]) or len(r["masks"]) < 3:
        print(f"Report for {name}: method failed or has < 3 masks -- skipped")
        report_rows.append(dict(method=name, schedule=schedule, ok=False))
        continue
    d = os.path.join(OUT, f"report_{name.replace('@', '_')}")
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.startswith("mask-") and f.endswith(".png"):
            os.remove(os.path.join(d, f))
    for i, m in r["masks"].items():
        cv2.imwrite(os.path.join(d, f"mask-{frames[i]['frame_id']:04d}.png"), (m > 0).astype(np.uint8) * 255)
    src = "sam2" if name.startswith("sam2") else "grabcut" if "grabcut" in name else "render"
    with open(os.path.join(d, "init.json"), "w") as fh:
        json.dump(dict(method=name, cam_T_base_init=to_m(r["X"]).tolist(), mask_source=src,
                       runtime_s=r["runtime_s"], registration={k: v for k, v in r["info"].items()
                                                              if k in ("score_start", "score_best", "appearance",
                                                                       "correction_deg", "correction_mm")} or None,
                       frames=[frames[i]["frame_id"] for i in sorted(r["masks"])]), fh, indent=2, default=float)
    rname = f"{stem}_{name.replace('@', '_')}_{schedule}"
    cmd = [sys.executable, "-u", CMP, "--hand-eye-root", ROOT, "--camera", ma.camera, "--init-from", d,
           "--mask-schedule", schedule, "--mask-passes", str(ma.mask_passes), *SPLIT_ARGS,
           "--eval-dir", ma.eval_dir, "--out-dir", os.path.join(d, "out"), "--report-name", rname,
           "--seg-frames", str(ma.seg_frames), "--sam2-python", ma.sam2_python, "--sam2-checkpoint", ma.sam2_checkpoint,
           "--sam2-config", ma.sam2_config]
    cmd += ["--no-annotate"] if ma.no_annotate else []
    cmd += ["--no-mask-baseline"] if ma.no_mask_baseline else []
    print(f"\nReport for {name} ({schedule}): running hand_eye_diff_render_comparison.py --init-from {d}", flush=True)
    rc = subprocess.run(cmd).returncode
    row = dict(method=name, schedule=schedule, ok=rc == 0, init_dir=d,
               pdf=os.path.join(ma.eval_dir, rname + ".pdf"), json=os.path.join(ma.eval_dir, rname + ".json"))
    if rc == 0 and os.path.exists(row["json"]):
        J = json.load(open(row["json"]))
        o = J["overall_on_test"]["diff-render (markerless)"]
        row.update(held_out_clevis_mm=o["mean_clevis_displacement_mm"], held_out_rot_deg=o["rotation_err_deg"],
                   mask_evaluation=bool(J.get("mask_baseline")))
        mvs = os.path.join(ma.eval_dir, rname + "_mask_vs_segmentation.pdf")
        row["mask_vs_segmentation_pdf"] = mvs if os.path.exists(mvs) else None
        print(f"Report for {name}: held-out {row['held_out_clevis_mm']:.2f} mm / {row['held_out_rot_deg']:.2f} deg; "
              f"mask evaluation {'included' if row['mask_evaluation'] else 'not run (no manual segmentations)'}")
        row["health"] = J.get("health")
        if not report_rows or not any(r.get("calibration_jsons") for r in report_rows):
            row["calibration_jsons"] = write_calibration_jsons(J, ma.eval_dir)
    else:
        print(f"Report for {name}: hand_eye_diff_render_comparison.py exited with {rc}")
    report_rows.append(row)

# ── masks + report ───────────────────────────────────────────────────────────────────────────────────────────
for name, r in results.items():
    d = os.path.join(OUT, name.replace("@", "_"))
    os.makedirs(d, exist_ok=True)
    for i, m in r["masks"].items():
        cv2.imwrite(os.path.join(d, f"mask-{frames[i]['frame_id']:04d}.png"), (m > 0).astype(np.uint8) * 255)

os.makedirs(ma.eval_dir, exist_ok=True)
pdf_path = os.path.join(ma.eval_dir, stem + ".pdf")
show = TRAIN[::max(1, len(TRAIN) // 5)][:5]
with PdfPages(pdf_path) as pdf:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(f"Initial mask methods -- {ROOT}\nreference camera {CAMERA}; scored vs the ground-truth clevis "
                 f"silhouette on frames {[frames[i]['frame_id'] for i in TRAIN]}", fontsize=10)
    cols = ["method", "masks", "IoU", "IoU (DR region)", "centroid err (px)", "init clevis (mm)", "init rot (deg)",
            "time (s)", "after DR, held out"]
    cells = []
    for s in summary:
        if not s["ok"]:
            cells.append([s["method"] + (" *" if s["method"] in BASELINES else ""), "failed", "", "", "", "", "",
                          f"{s['runtime_s']:.0f}", ""])
            continue
        cells.append([s["method"] + (" *" if s["method"] in BASELINES else ""), f"{s['n_masks']}/{s['n_frames']}", f"{s['mean_iou']:.3f}", f"{s['mean_iou_dr']:.3f}",
                      f"{s['median_centroid_px']:.0f}" if s["median_centroid_px"] is not None else "-",
                      f"{s.get('init_clevis_mm', float('nan')):.1f}", f"{s.get('init_rot_deg', float('nan')):.1f}",
                      f"{s['runtime_s']:.0f}",
                      "; ".join(f"{d['schedule']}/{d['start']}: {d['dr_clevis_mm']:.1f}mm {d['dr_rot_deg']:.1f}deg"
                                for d in dr_rows if d["method"] == s["method"]) or "-"])
    tab = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.6)
    notes = (["* scene-prior baseline (framing / background heuristics)"] if any(m in BASELINES for m in ma.methods) else [])
    notes += [f"setup-joint calibration alone: {d_suj:.1f} mm / {r_suj:.1f} deg",
             f"marker-only hand-eye, held-out frames {[frames[i]['frame_id'] for i in TEST]}: "
             f"{d_mk:.2f} mm / {r_mk:.2f} deg"]
    if reg_info:
        notes.append(f"stereo-kinematic registration: correction {reg_info['correction_deg']:.1f} deg / "
                     f"{reg_info['correction_mm']:.1f} mm, score {reg_info['score_suj']:.3f} -> {reg_info['score_best']:.3f}")
    notes += [f"{s['method']}: {s['info']['error']}" for s in summary if not s["ok"]]
    ax.text(0, 0.25, "\n".join(notes), fontsize=8, va="top", family="monospace", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)
    if sweep_rows or seed_rows:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        ax.set_title(f"Robustness of sam2_suj_stereo -- {ROOT}\nDR errors on the held-out frames "
                     f"{[frames[i]['frame_id'] for i in TEST]} (frozen schedule)", fontsize=10)
        f2 = lambda v: "-" if v is None else f"{v:.2f}"
        if sweep_rows:
            cells = [[str(r["k"]), f"{r['prompt_clevis_mm']:.1f} / {r['prompt_rot_deg']:.1f}",
                      f"{r.get('n_masks', 0)}", f2(r.get("iou_vs_unperturbed")), f2(r.get("iou_vs_gt")),
                      f"{f2(r.get('dr_perturbed_masks_mm'))} / {f2(r.get('dr_perturbed_masks_deg'))}",
                      f"{r['dr_unperturbed_masks_mm']:.2f} / {r['dr_unperturbed_masks_deg']:.2f}"] for r in sweep_rows]
            ok = [r for r in sweep_rows if "dr_perturbed_masks_mm" in r]
            if ok:
                cells.append(["median", "", "", f"{np.median([r['iou_vs_unperturbed'] for r in ok]):.2f}",
                              f"{np.median([r['iou_vs_gt'] for r in ok]):.2f}",
                              f"{np.median([r['dr_perturbed_masks_mm'] for r in ok]):.2f} / "
                              f"{np.median([r['dr_perturbed_masks_deg'] for r in ok]):.2f}",
                              f"{np.median([r['dr_unperturbed_masks_mm'] for r in sweep_rows]):.2f} / "
                              f"{np.median([r['dr_unperturbed_masks_deg'] for r in sweep_rows]):.2f}"])
                cells.append(["worst", "", "", f"{min(r['iou_vs_unperturbed'] for r in ok):.2f}",
                              f"{min(r['iou_vs_gt'] for r in ok):.2f}",
                              f"{max(r['dr_perturbed_masks_mm'] for r in ok):.2f} / "
                              f"{max(r['dr_perturbed_masks_deg'] for r in ok):.2f}",
                              f"{max(r['dr_unperturbed_masks_mm'] for r in sweep_rows):.2f} / "
                              f"{max(r['dr_unperturbed_masks_deg'] for r in sweep_rows):.2f}"])
            t = ax.table(cellText=cells, colLabels=[
                "#", "prompt pose vs GT\n(mm / deg)", "masks", "mask IoU vs\nunperturbed", "mask IoU\nvs GT",
                "DR: perturbed masks\n+ start (mm / deg)", "DR: unperturbed masks,\nperturbed start"],
                loc="upper center", cellLoc="center", bbox=[0, 0.42, 1, 0.5])
            t.auto_set_font_size(False)
            t.set_fontsize(8)
            ax.text(0, 0.97, f"Prompt-perturbation sweep: each prompt pose is {ma.sweep_rot_deg:g} deg (about the "
                    f"tool pivot) + {ma.sweep_trans_mm:g} mm from the registration, random seeded directions.",
                    fontsize=8, transform=ax.transAxes)
        if seed_rows:
            cells = [[str(r["seed"]), f"{r['vs_seed0_mm']:.2f} / {r['vs_seed0_deg']:.2f}",
                      f"{r['vs_gt_mm']:.1f} / {r['vs_gt_deg']:.1f}", f"{r['score']:.3f}"] for r in seed_rows]
            t = ax.table(cellText=cells, colLabels=["registration seed", f"vs seed {ma.seed} (mm / deg)",
                                                    "vs GT (mm / deg)", "score"],
                         loc="lower center", cellLoc="center", bbox=[0.15, 0.02, 0.7, 0.3])
            t.auto_set_font_size(False)
            t.set_fontsize(8)
        pdf.savefig(fig)
        plt.close(fig)
    for name, r in results.items():
        fig, axs = plt.subplots(1, len(show), figsize=(11, 3.2))
        for a, i in zip(np.atleast_1d(axs), show):
            img = images[i].copy()
            m = r["masks"].get(i)
            if m is not None and m.any():
                img[m > 0] = (0.55 * img[m > 0] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
            cs, _ = cv2.findContours(gt_sil[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (0, 255, 0), 4)
            ys, xs = np.nonzero(gt_sil[i]) if gt_sil[i].any() else (np.array([img_H // 2]), np.array([img_W // 2]))
            cy, cx = int(ys.mean()), int(xs.mean())
            crop = img[max(0, cy - 350):cy + 350, max(0, cx - 500):cx + 500]
            a.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            a.set_title(f"frame {frames[i]['frame_id']}", fontsize=8)
            a.axis("off")
        s = next(x for x in summary if x["method"] == name)
        fig.suptitle(f"{name}: mask (red) vs ground-truth clevis (green)" +
                     ("" if s["ok"] else f" -- FAILED: {s['info']['error'][:90]}"), fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
json_path = os.path.join(ma.eval_dir, stem + ".json")
with open(json_path, "w") as fh:
    json.dump(dict(generated=datetime.datetime.now().isoformat(timespec="seconds"), dataset=ROOT,
                   reference_camera=CAMERA, dataset_reference_camera=DATASET_CAMERA,
                   train_frames=[frames[i]["frame_id"] for i in TRAIN],
                   setup_joint_vs_gt=dict(clevis_mm=d_suj, rot_deg=r_suj), registration=reg_info,
                   marker_only_vs_gt_held_out=dict(clevis_mm=d_mk, rot_deg=r_mk), dr_runs=dr_rows,
                   prompt_sweep=dict(rot_deg=ma.sweep_rot_deg, trans_mm=ma.sweep_trans_mm, rows=sweep_rows),
                   registration_seeds=seed_rows, scene_prior_baselines=[m for m in ma.methods if m in BASELINES],
                   comparison_reports=report_rows,
                   methods=summary), fh, indent=2, default=float)
print(f"Report -> {pdf_path}\nResult -> {json_path}\nMasks  -> {OUT}/<method>/")
