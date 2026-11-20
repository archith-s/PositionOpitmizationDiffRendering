"""
make_fig_chain.py -- fig:chain (dVRK kinematic chain) as a vector PDF with readable labels.

Source: the dVRK manual's dVRK-transformations-SUJ.svg
(https://dvrk.readthedocs.io/main/_images/dVRK-transformations-SUJ.svg, saved in figures/src/). At column width
its labels print at ~4 pt, so every label is enlarged in place: a label inside a box is scaled with its box
about the box centre (boxes kept inside the canvas), frame names about their own anchor, the title with its
box. Arrows and axes are untouched. The legend row is cropped off, as in the paper's original Fig. 1. Fonts
are mapped to the metric-compatible Liberation Sans / Mono.

Needs cairosvg (not in the diff_render env; any Python with `pip install cairosvg` works):
  python make_fig_chain.py [--width-in 3.4]  ->  figures/src/chain.pdf (+ chain.png preview)
"""
import os, re, argparse
import cairosvg

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "figures", "src", "dVRK-transformations-SUJ.svg")
ap = argparse.ArgumentParser()
ap.add_argument("--width-in", type=float, default=3.4, help="printed width (\\columnwidth)")
ap.add_argument("--k-box", type=float, default=1.45, help="scale of boxed (ROS topic) labels")
ap.add_argument("--k-frame", type=float, default=1.5, help="scale of frame names")
ap.add_argument("--k-title", type=float, default=1.2, help="scale of the title box")
a = ap.parse_args()

s = open(SRC).read()
X_LO, X_HI, Y_LO, Y_HI = 508, 3492, 325, 2150     # canvas (translate(-508 -325)); legend row (y > 2200) dropped
MARGIN = 6

rects = []
for m in re.finditer(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"[^>]*/>', s):
    x, y, w, h = map(float, m.groups())
    rects.append(dict(span=m.span(), x=x, y=y, w=w, h=h, title=w > 600 and h > 200 and x < 600))


def owner(px, py):
    for r in rects:
        if r["x"] <= px <= r["x"] + r["w"] and r["y"] - 10 <= py <= r["y"] + r["h"] + 10:
            return r
    return None


# new geometry of each rect
for r in rects:
    k = a.k_title if r["title"] else a.k_box
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    nw, nh = r["w"] * k, r["h"] * k
    ncx = min(max(cx, X_LO + MARGIN + nw / 2), X_HI - MARGIN - nw / 2)
    ncy = min(max(cy, Y_LO + MARGIN + nh / 2), Y_HI - MARGIN - nh / 2)
    r.update(k=k, cx=cx, cy=cy, ncx=ncx, ncy=ncy, nw=nw, nh=nh)

edits = []
for r in rects:
    old = s[r["span"][0]:r["span"][1]]
    new = re.sub(r'x="[\d.]+" y="[\d.]+" width="[\d.]+" height="[\d.]+"',
                 f'x="{r["ncx"] - r["nw"] / 2:.1f}" y="{r["ncy"] - r["nh"] / 2:.1f}" '
                 f'width="{r["nw"]:.1f}" height="{r["nh"]:.1f}"', old)
    edits.append((r["span"], new))

for m in re.finditer(r'<text([^>]*)>', s):
    attrs = m.group(1)
    fs = float(re.search(r'font-size="([\d.]+)"', attrs).group(1))
    tx, ty = map(float, re.search(r'matrix\(1 0 0 1 ([\d.]+) ([\d.]+)\)', attrs).groups())
    if ty > Y_HI:                                   # legend
        continue
    r = owner(tx, ty)
    if r is not None:
        k = r["k"]
        nx, ny = r["ncx"] + k * (tx - r["cx"]), r["ncy"] + k * (ty - r["cy"])
    else:
        # baseline anchor: keep the top of the enlarged name where the old one was (clear of the axes arrows)
        k = a.k_frame
        nx, ny = tx + 0.25 * (k - 1) * fs, ty + 0.75 * (k - 1) * fs
    na = re.sub(r'font-size="[\d.]+"', f'font-size="{fs * k:.1f}"', attrs)
    na = re.sub(r'matrix\(1 0 0 1 [\d.]+ [\d.]+\)', f'matrix(1 0 0 1 {nx:.2f} {ny:.2f})', na)
    edits.append((m.span(), f"<text{na}>"))

for (i, j), new in sorted(edits, reverse=True):
    s = s[:i] + new + s[j:]
s = s.replace("Courier New,Courier New_MSFontService,sans-serif", "Liberation Mono,Courier New,monospace")
s = s.replace("Arial,Arial_MSFontService,sans-serif", "Liberation Sans,Arial,sans-serif")

# crop to the diagram (canvas coordinates are offset by translate(-508 -325))
vw, vh = X_HI - X_LO, Y_HI - Y_LO
h_in = a.width_in * vh / vw
s = re.sub(r'<svg width="\d+" height="\d+"',
           f'<svg width="{a.width_in}in" height="{h_in:.3f}in" viewBox="0 0 {vw} {vh}"', s, count=1)

out = os.path.join(HERE, "..", "figures", "src", "chain")
open(out + ".svg", "w").write(s)
cairosvg.svg2pdf(bytestring=s.encode(), write_to=out + ".pdf")
cairosvg.svg2png(bytestring=s.encode(), write_to=out + ".png", output_width=1600)
print(f"wrote {out}.pdf ({a.width_in} x {h_in:.2f} in)")
