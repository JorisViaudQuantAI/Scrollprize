"""score_trace_shot.py SCREENSHOT CASE ORIGINAL_PNG OUT_PNG : score a red trace drawn on a cropped screenshot
(no cyan corners). Registration = SIFT matches between the screenshot (red stroke inpainted) and the original image,
similarity transform by RANSAC. Then the same stroke extraction and metrics as score_trace.py. OUT_PNG: check image
(original frame, truth green, machine blue, person's stroke red)."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/user/vesuvius/core/code")
import score_trace as st
shot, case, orig, out = sys.argv[1:5]
k = json.load(open(st.KEY))[case]; W, H = k["mapping"]["image_wh"]
a = cv2.imread(shot, cv2.IMREAD_COLOR); o = cv2.imread(orig, cv2.IMREAD_COLOR)
assert o.shape[1] == W and o.shape[0] == H
hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(float)
red = (((hsv[..., 0]*2 <= 22) | (hsv[..., 0]*2 >= 280)) & (hsv[..., 1]/255 >= 0.45) & (hsv[..., 2]/255 >= 0.35)).astype(np.uint8)
ga = cv2.cvtColor(cv2.inpaint(a, cv2.dilate(red, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA), cv2.COLOR_BGR2GRAY)
go = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create(6000)
ka, da = sift.detectAndCompute(ga, None); ko, do = sift.detectAndCompute(go, None)
m = cv2.BFMatcher().knnMatch(da, do, k=2)
good = [x for x, y in m if x.distance < 0.7*y.distance]
pa = np.float32([ka[g.queryIdx].pt for g in good]); po = np.float32([ko[g.trainIdx].pt for g in good])
M, inl = cv2.estimateAffinePartial2D(pa, po, method=cv2.RANSAC, ransacReprojThreshold=2.0)
inl = inl.ravel().astype(bool)
res_px = np.linalg.norm((pa[inl] @ M[:, :2].T + M[:, 2]) - po[inl], axis=1)
scale = float(np.hypot(M[0, 0], M[1, 0])); rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
# stroke pixels of the screenshot mapped to the original frame (no resampling of colours)
ys, xs = np.nonzero(red)
p = np.c_[xs, ys].astype(np.float32) @ M[:, :2].T + M[:, 2]
cols = {}
for x, y in p: cols.setdefault(int(round(x)), []).append(y)
tr = {x: float(np.median(v)) for x, v in cols.items()}
truth = {int(round(x)): y for x, y in k["truth"]}
top = k["mapping"]["strip_px"]
mach = {int(round(x)): y for x, y in k["machine_poly"] if top <= y < H}
r = dict(case=case, matches=len(good), inliers=int(inl.sum()), scale=round(scale, 4), rot_deg=round(rot, 3),
         reg_residual_px_median=round(float(np.median(res_px)), 2), reg_residual_px_p95=round(float(np.percentile(res_px, 95)), 2),
         stroke_columns=len(tr), person_vs_truth=st.metrics(tr, truth, k), machine_vs_truth=st.metrics(mach, truth, k))
print(json.dumps(r, indent=1))
c = o.copy()
for d, col in ((truth, (0, 255, 0)), (mach, (255, 128, 0)), (tr, (0, 0, 255))):
    for x, y in d.items():
        if 0 <= x < W and 0 <= y < H: cv2.circle(c, (int(x), int(round(y))), 1, col, -1)
cv2.imwrite(out, c)
