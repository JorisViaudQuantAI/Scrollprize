"""geom_g23.py DIR : geometry check of the g23 grown surfaces before any ink (rule in blind_charts/README.md section 3).
DIR holds flat_<seed>_<build>/ tifxyz folders. Prints, per surface: valid cells, area cm2, median |distance| to the award mesh
over the overlap and overlap share; then pairwise median distance between surfaces where they overlap."""
import sys, glob, os, itertools, numpy as np
sys.path.insert(0, "/home/user/vesuvius/core/code")
from core_lib import MeshScorer, load_tifxyz
D = sys.argv[1]; UM = 9.362
win = MeshScorer("/home/user/vesuvius/hq/win")
S = {}
for d in sorted(glob.glob(D + "/**/flat_*", recursive=True)):
    if not os.path.exists(d + "/z.tif"): continue
    X, v = load_tifxyz(d); n = os.path.basename(d)[5:]
    pts = X[v]; step = np.linalg.norm(np.diff(X, axis=1), axis=-1)[v[:, 1:] & v[:, :-1]]
    area = v.sum() * np.median(step) ** 2 * (UM / 1e4) ** 2
    sub = pts[:: max(1, len(pts) // 20000)]
    s = win.dist(sub); ok = np.isfinite(s) & (np.abs(s) < 200)
    S[n] = (d, sub)
    print(f"{n}: cells {v.sum()}, area {area:.2f} cm2, step {np.median(step):.1f} vox; award overlap {ok.mean():.2f}"
          + (f", median |d| {np.median(np.abs(s[ok])):.1f}, signed median {np.median(s[ok]):+.1f}, p10/p90 {np.percentile(s[ok],10):+.1f}/{np.percentile(s[ok],90):+.1f}" if ok.sum() > 50 else ", no overlap"))
for a, b in itertools.combinations(sorted(S), 2):
    sc = MeshScorer(S[b][0]); s = sc.dist(S[a][1]); ok = np.isfinite(s) & (np.abs(s) < 200)
    print(f"{a} vs {b}: overlap {ok.mean():.2f}" + (f", median |d| {np.median(np.abs(s[ok])):.1f}" if ok.sum() > 50 else ""))
