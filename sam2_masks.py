"""
sam2_masks.py -- SAM 2 tool masks from automatic box / point prompts. Runs in the `sam2` conda env
(~/miniconda3/envs/sam2: torch 2.5 + facebookresearch/sam2), called by hand_eye_diff_render_method.py as a
subprocess, so the diff_render env is untouched.

  ~/miniconda3/envs/sam2/bin/python sam2_masks.py --job job.json --out OUT_DIR

job.json:
  {"checkpoint": ".../sam2.1_hiera_small.pt", "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
   "mode": "image" | "video",
   "frames": [{"id": 0, "image": "/abs/left_rect-0000.png",
               "prompt": true,                       # video mode: whether this frame gets the prompt
               "box": [x0, y0, x1, y1] | null, "pos": [[x, y], ...], "neg": [[x, y], ...]}, ...]}

image mode: each frame segmented on its own from its prompt (single-mask output: a box disambiguates).
video mode: the frames, in the given order, are treated as one video; the prompted frames are added as
            conditioning frames and the mask is propagated to every frame (forward, then backward).
SAM decides the boundary from the pixels; the prompt only says which object.
Writes OUT_DIR/mask-XXXX.png (0/255) and OUT_DIR/sam2_scores.json.
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
job = json.load(open(a.job))
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
frames = job["frames"]
scores, t0 = {}, time.time()


def prompt_args(f):
    pts = [p for p in f.get("pos", [])] + [p for p in f.get("neg", [])]
    lab = [1] * len(f.get("pos", [])) + [0] * len(f.get("neg", []))
    return (np.array(pts, np.float32) if pts else None, np.array(lab, np.int32) if pts else None,
            np.array(f["box"], np.float32) if f.get("box") else None)


def save(fid, m):
    cv2.imwrite(os.path.join(a.out, f"mask-{fid:04d}.png"), (m > 0).astype(np.uint8) * 255)


with torch.inference_mode(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
    if job["mode"] == "image":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        pred = SAM2ImagePredictor(build_sam2(job["config"], job["checkpoint"], device=dev))
        for f in frames:
            img = cv2.cvtColor(cv2.imread(f["image"]), cv2.COLOR_BGR2RGB)
            pred.set_image(img)
            pts, lab, box = prompt_args(f)
            m, s, _ = pred.predict(point_coords=pts, point_labels=lab, box=box, multimask_output=False)
            save(f["id"], m[0])
            scores[f["id"]] = float(s[0])
    else:
        from sam2.build_sam import build_sam2_video_predictor
        pred = build_sam2_video_predictor(job["config"], job["checkpoint"], device=dev)
        tmp = tempfile.mkdtemp(prefix="sam2_video_")
        try:
            for k, f in enumerate(frames):                 # SAM 2's video loader reads <index>.jpg in order
                cv2.imwrite(os.path.join(tmp, f"{k:05d}.jpg"), cv2.imread(f["image"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            state = pred.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            for k, f in enumerate(frames):
                if f.get("prompt"):
                    pts, lab, box = prompt_args(f)
                    pred.add_new_points_or_box(state, frame_idx=k, obj_id=1, points=pts, labels=lab, box=box)
            out = {}
            for rev in (False, True):
                for k, ids, logits in pred.propagate_in_video(state, reverse=rev):
                    if k not in out:
                        out[k] = (logits[0, 0] > 0).cpu().numpy()
            for k, f in enumerate(frames):
                save(f["id"], out.get(k, np.zeros(cv2.imread(f["image"]).shape[:2], bool)))
                scores[f["id"]] = None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
json.dump(dict(scores=scores, runtime_s=time.time() - t0, mode=job["mode"]),
          open(os.path.join(a.out, "sam2_scores.json"), "w"), indent=2)
print(f"sam2: {len(frames)} frames, {job['mode']} mode, {time.time() - t0:.1f}s")
