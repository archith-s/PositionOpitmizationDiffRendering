"""gui_screenshot.py -- screenshot of hand_eye_rodrigues_dataset.py's alignment window (figures/src/gui_*.png).
Opens the real GUI on a frame of an (extracted copy of an) alignment dataset, restores that frame's saved
correction (works around the GUI's slider bug, see below), grabs the window with ImageMagick `import`, closes it.
Never presses a key, so nothing is saved. Needs a display.
  python3 gui_screenshot.py <dataset_dir> <frame> <out.png> <win_w> <win_h>
  (paper: 1940 1420 -> gui_big.png, 560 700 -> gui_small.png; frame 10 of a copy of
   ~/MarkerlessCalibDatasets/run1.1/hand_eye_rodrigues_dataset)
"""
import sys, os, time, subprocess
sys.path.insert(0, os.path.expanduser('~/hand_eye_collection_scripts'))
import cv2
import hand_eye_rodrigues_dataset as H
out_dir, frame, shot = sys.argv[1], int(sys.argv[2]), sys.argv[3]
p, meta, recs, K, D = H.load_dataset_for_alignment(out_dir)
a = H.AlignmentPass(out_dir, p, meta, recs, K, D, 0.01, 0.010, 12.0, 0.002, 0.050, 180.0)  # main()'s defaults
cv2.resizeWindow(H.ALIGN_WINDOW_NAME, int(sys.argv[4]), int(sys.argv[5]))
cv2.setTrackbarPos('Image', H.ALIGN_WINDOW_NAME, frame)
for _ in range(10): cv2.waitKey(30)
# _load_frame's slider updates re-read half-updated sliders and clobber the saved correction (GUI bug);
# set all sliders first, then restore the exact saved values and redraw.
sv = recs[frame]['manual_correction']
tr, rr = a._effective_ranges()
names = ['Trans X', 'Trans Y', 'Trans Z', 'Rot X', 'Rot Y', 'Rot Z']
pos = [H.value_to_slider(v, tr) for v in sv['trans_m']] + [H.value_to_slider(v, rr) for v in sv['rot_deg']]
for n, q in zip(names, pos):
    cv2.setTrackbarPos(n, H.ALIGN_WINDOW_NAME, q)
a.current_trans_m, a.current_rot_deg = list(sv['trans_m']), list(sv['rot_deg'])
a._render()
t0 = time.time()
while time.time() - t0 < 3.0:
    cv2.waitKey(30)
wid = subprocess.run(['xwininfo', '-name', H.ALIGN_WINDOW_NAME], capture_output=True, text=True).stdout
wid = [l for l in wid.splitlines() if 'Window id' in l][0].split()[3]
subprocess.run(['import', '-window', wid, shot], check=True)
for _ in range(10): cv2.waitKey(30)
cv2.destroyAllWindows()
print('saved', shot, wid)
