"""figs.py SCROLL LINE : m7 slice with the radial line and crossings; distance map of the award-sheet chart."""
import json, sys
import numpy as np, cv2
from chunkstore import Store, m7_key
from core_lib import load_tifxyz
from run_core import MESH, OUT

scroll, lid = sys.argv[1], sys.argv[2]
od = f"{OUT}/{scroll}/line{lid}"
J = json.load(open(f"{od}/crossings.json")); info, cr = J["info"], J["crossings"]
s = Store(m7_key(scroll), 0)
a = np.array(info["axis_xy"]); d = np.array(info["dir"]); z = info["z"]
pc = a + info["t_win"] * d
hw = 400
x0, y0 = int(pc[0]) - hw, int(pc[1]) - hw
sl = s.box(z, z + 1, y0, y0 + 2 * hw, x0, x0 + 2 * hw)[0]
im = cv2.cvtColor(np.where(sl > 0, 200, 30).astype(np.uint8), cv2.COLOR_GRAY2BGR)
X, v = load_tifxyz(MESH[scroll])
P = X[v & (np.abs(X[..., 2] - z) < 2)]
for p in P:
    cv2.circle(im, (int(p[0] - x0), int(p[1] - y0)), 2, (0, 0, 255), -1)
t = np.linspace(0, 6000, 2)
p0 = a - x0; p1 = a + 6000 * d - np.array([x0, y0]) + np.array([x0, y0]) - np.array([x0, y0])
cv2.line(im, (int(p0[0]), int(a[1] - y0)), (int(a[0] + 6000 * d[0] - x0), int(a[1] + 6000 * d[1] - y0)), (255, 200, 0), 1)
for i, c in enumerate(cr):
    q = (int(c["xyz"][0] - x0), int(c["xyz"][1] - y0))
    col = (0, 255, 0) if i == info["i_win"] else (0, 200, 255)
    cv2.circle(im, q, 5, col, 1)
im = cv2.resize(im, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
cv2.putText(im, f"{scroll} line {lid} z={z}: m7 (grey), award mesh (red), ray (blue), crossings (orange; award-sheet crossing green)",
            (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
cv2.imwrite(f"{od}/slice_line{lid}.png", im)
# distance map of the chart at the award crossing
f = np.load(f"{od}/charts/c{info['i_win']:03d}.npz")
dd = f["dist_award"]; vld = f["valid"]
img = np.clip(np.abs(dd) / 8.0 * 255, 0, 255)
img = cv2.applyColorMap(np.nan_to_num(img).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
img[~vld] = (60, 60, 60)
img[vld & ~np.isfinite(dd)] = (255, 255, 255)
img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
cv2.putText(img, "|dist| to award mesh, 0 (dark) .. 8+ vox (yellow); grey=invalid, white=off mesh", (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
cv2.imwrite(f"{od}/chart_dist_line{lid}.png", img)
print("ok", od)
