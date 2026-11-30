"""win_g23.py JOBDIR NAME OUTDIR : fixed-rule 2 x 2 cm window of a grown surface (g23 rule, blind_charts/README.md section 3).
Maps at 20 px/mm (full__NAME__stasc/stdesc), valid = CT layer 20 > 0. Stronger order = larger share above 0.5 over the valid
area. Window 400 x 400 px, step 20 px, at least 90 % valid, chosen = largest share above 0.5 in the stronger order
(ties: first in raster order). Writes OUTDIR/NAME_strong.png, NAME_weak.png (same window, other order) and NAME_win.json."""
import sys, json, cv2, numpy as np
J, N, O = sys.argv[1:4]
A = cv2.imread(f"{J}/full__{N}__stasc__studio_z+0.png", 0); D = cv2.imread(f"{J}/full__{N}__stdesc__studio_z+0.png", 0)
C = cv2.imread(f"{J}/full__{N}__20.png", 0)
h = min(A.shape[0], C.shape[0]); w = min(A.shape[1], C.shape[1]); A, D, V = A[:h, :w], D[:h, :w], (C[:h, :w] > 0)
sa = float((A[V] > 127).mean()); sd = float((D[V] > 127).mean()); strong = "asc" if sa >= sd else "desc"
S, Wk = (A, D) if strong == "asc" else (D, A)
W = 400; best = None
ii = lambda m: cv2.integral(m.astype(np.uint8))
IS, IV = ii((S > 127) & V), ii(V)
box = lambda I, y, x: int(I[y + W, x + W] - I[y, x + W] - I[y + W, x] + I[y, x])
if h >= W and w >= W:
    for y in range(0, h - W + 1, 20):
        for x in range(0, w - W + 1, 20):
            nv = box(IV, y, x)
            if nv < 0.9 * W * W: continue
            s = box(IS, y, x) / nv
            if best is None or s > best[0]: best = (s, y, x)
if best is None: sys.exit(f"{N}: no 2x2 cm window with 90 % valid (map {w}x{h})")
s, y, x = best
cv2.imwrite(f"{O}/{N}_strong.png", S[y:y + W, x:x + W]); cv2.imwrite(f"{O}/{N}_weak.png", Wk[y:y + W, x:x + W])
r = dict(name=N, map_wh=[w, h], share_asc=round(sa, 4), share_desc=round(sd, 4), strong=strong, window_xy=[x, y], window_share=round(s, 4),
         weak_share_same_window=round(float((Wk[y:y + W, x:x + W][V[y:y + W, x:x + W]] > 127).mean()), 4))
json.dump(r, open(f"{O}/{N}_win.json", "w")); print(json.dumps(r))
