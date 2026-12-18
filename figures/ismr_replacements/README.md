# Replacements for "ISMR Template and Figures.pdf"

Everything here comes from the new markerless runs (`~/MarkerlessCalibDatasets/run1.1`–`run1.5`, method
`hand_eye_diff_render_method.py`, `sam2_suj_stereo:frozen`, reports of 2026-12-10):

- **Single-frame images** come from **run1.1**, the best capture. It has the lowest held-out DR translation error
  (1.30 mm), the best fit to its own masks (valid IoU 0.961) and the best SAM 2 mask accuracy (DR-region IoU 0.915).
- **Tables** pool all five captures.

Regenerate with (from `PoseOptimizerCode/`, diff_render env):

```
python make_paper_figures.py --png-preview   # fig_* (also figures/paper_figures.pdf, pages listed in paper_figures_pages.txt)
python make_summary_tables.py                # table_* (.pdf vector, .png 300 dpi) + summary_tables.json (every number)
```

| ISMR doc item (old) | Replacement | Source |
|---|---|---|
| Figure 1 – dVRK kinematic chain | unchanged (dVRK manual diagram, no data) | — |
| Table 1 – reference validation vs hand segmentation (10 frames) | `table_ref_validation` | 5 captures × 10 frames |
| Figure 2 – reference validation example | `fig_ref_valid` | run1.1, validation frame 0 |
| Table 2 – calibration accuracy on held-out frames | `table_accuracy` (+ `table_stages`, new) | 5 captures |
| Figure 3 – qualitative comparison, held-out frame | `fig_qualitative` | run1.1, held-out frame 22 |
| Table 4 – calibration run time | `table_runtime` | 5 captures |
| Table 2 – generated mask vs hand segmentation | `table_mask_validation` | 5 captures × 10 frames |
| (paper) Fig. 1 pipeline panels | `fig_pipeline_*` | run1.1 |
| (paper) mask validation figure | `fig_mask_valid` | run1.1, training frame 10 |
| (paper) alignment interface | `fig_interface` | run1.1 reference set, frame 10 |

## Captions (paste-ready)

**Table 1. Reference-calibration validation against hand segmentation.** Mean IoU and pose error per capture
between the reference clevis silhouette/pose and an independently hand-drawn segmentation (10 frames per capture,
none used to build the reference), with statistics over all 50 frames. Mean IoU is 0.656 ± 0.083. The pose
best fitting the drawn mask differs from the reference by 1.57 mm in the image plane and 9.06 mm in depth on
average; a single silhouette constrains depth weakly.

**Figure 2. Reference-calibration validation example** (run1.1, validation frame 0, IoU 0.719). (a) Reference
silhouette over the hand-drawn mask (overlap yellow, reference-only red, drawn-only green). (b) Reference
silhouette (red), the clevis pose best fitting the drawn mask (cyan) and the drawn outline (dashed green).

**Table 2. Calibration accuracy on held-out frames.** Mean translation error, rotation error and IoU over the
five held-out frames of each capture, for the marker-based (hand-eye) and markerless (diff-render) calibrations,
each scored against that capture's reference. Each capture is fit on frames 0–19 and evaluated on 20–24.
- Mean ± std over captures: hand-eye 4.54 ± 3.02 mm / 2.40 ± 1.76 deg / 0.449 ± 0.201 IoU; diff-render
  2.05 ± 0.58 mm / 5.46 ± 2.72 deg / 0.694 ± 0.071 IoU.

**Table 3 (new). Held-out error after each stage.**
- The setup-joint calibration places the clevis 18.89 ± 4.07 mm and 5.24 ± 2.85 deg from the reference.
- Stereo-kinematic registration shifts it by 20.5 ± 5.2 mm, which cuts the translation error to 2.89 ± 1.39 mm.
  Rotation is kept on purpose.
- Differentiable rendering reaches 2.05 ± 0.58 mm and 5.46 ± 2.72 deg.

**Figure 3. Qualitative calibration comparison** (run1.1, held-out frame 22). Top: reference clevis overlay (green)
vs. hand-eye calibration (orange; 2.66 mm, 4.00 deg, IoU 0.539). Bottom: reference vs. diff-render calibration
(copper; 1.14 mm, 4.60 deg, IoU 0.743). Axes: clevis frame under each calibration.

**Table 4. Markerless calibration run time** on an NVIDIA RTX 4060 for 20 training images, per capture:
- stereo matching + registration grid search: 25.0 s on average;
- SAM 2 masks: 5.5 s;
- four DR passes + outlier check: 21.8 s;
- total: 52.3 ± 1.9 s, about 2.6 s per image.

Hand-eye's routine time is still not measured.

**Table 5. SAM 2 masks vs. hand segmentation** (10 training frames per capture, 50 in all). Whole-image IoU is
0.608 ± 0.093, because the masks also cover the jaws, which the drawn clevis leaves out. Over the pixels the DR loss
uses (DR region) it is 0.881 ± 0.078. The clevis pose best fitting the SAM 2 mask is within 1.41 mm of the pose
best fitting the drawn mask in the image plane; most of the remaining difference is depth (8.01 mm).

**Pipeline panels** (run1.1, training frame 10; DR panel: frames 2, 9, 17; output: held-out frame 22):
- inputs (stereo pair, clevis CAD, joint readings);
- setup-joint start (clevis under the setup-joint calibration, 17.6 mm from the reference on average in this capture);
- stereo registration (disparity, clevis points before/after the shared 17.7 mm shift);
- SAM 2 prompt and mask, with the excluded regions darkened;
- DR before/after;
- output overlay.

**Mask validation** (run1.1, training frame 10: IoU 0.467, DR-region IoU 0.930). (a) SAM 2 mask vs. hand-drawn mask;
the darkened region is excluded from the DR loss. (b) SAM 2 mask (red), drawn mask (dashed green), and the clevis
poses best fitting each (magenta, cyan).
