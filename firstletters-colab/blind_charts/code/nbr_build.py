#!/usr/bin/env python3
"""nbr_build.py SCROLL VID UM SEED_CHART_DIR OUTDIR (PRIVATE): eight same-sheet neighbours of a blind chart, for a 2 x 2 cm window.
Targets are taken ON the seed chart at its four edge midpoints and four corners; the blind producer is run on the radial line through
each target (radius window +-14 voxels); a neighbour is kept if >= 12 % of its points lie within 5 voxels of the seed chart and its
valid share is >= 0.5. Writes OUTDIR/picks.json."""
import sys, os, json, csv, subprocess, numpy as np, tifffile
from scipy.spatial import cKDTree
S, V, UM, SEED, O = sys.argv[1:6]; SEED = os.path.abspath(SEED); O = os.path.abspath(O); sys.argv = sys.argv[:1]
sys.path.insert(0, '/home/user/vesuvius/core/code'); import run_blind as RB
def grid(d): return np.stack([tifffile.imread(f'{d}/{c}.tif').astype(np.float64) for c in 'xyz'], -1)
g = grid(SEED); m = g[..., 2] > 0; H, W = m.shape; ii, jj = np.nonzero(m); pt = cKDTree(g[m]); os.makedirs(O, exist_ok=True)
jobs = []
for a, fz in (('n', 0.05), ('c', 0.5), ('s', 0.95)):
    for b, fl in (('w', 0.05), ('c', 0.5), ('e', 0.95)):
        if a == b == 'c': continue
        k = np.argmin((ii - fz * (H - 1)) ** 2 + (jj - fl * (W - 1)) ** 2); t = g[ii[k], jj[k]]
        z = int(round(t[2])); ax, _ = RB.auto_axis(S, V, z); v = t[:2] - np.asarray(ax); r = float(np.hypot(*v)); th = float(np.degrees(np.arctan2(v[1], v[0])) % 360)
        jobs.append((a + b, z, round(th, 3), r, f'{O}/{a}{b}'))
ps = []
for n, z, th, r, dd in jobs:
    os.makedirs(dd, exist_ok=True)
    ps.append(subprocess.Popen(f"cd /home/user/vesuvius/core/code && timeout 400 env OMP_NUM_THREADS=1 python3 run_blind.py {S} {V} {z} {th} {r-14} {r+14} {dd} --umb auto --um {UM} > {dd}/log.tsv 2> {dd}/err.txt", shell=True))
    if len(ps) >= 2: [p.wait() for p in ps]; ps = []
[p.wait() for p in ps]
picks = []
for n, z, th, r, dd in jobs:
    best = None
    if os.path.exists(f'{dd}/manifest.tsv'):
        for row in csv.DictReader(open(f'{dd}/manifest.tsv'), delimiter='\t'):
            d = f"{dd}/{row['tifxyz_dir']}"
            if not os.path.exists(d + '/x.tif'): continue
            q = grid(d); p = q[q[..., 2] > 0]
            if len(p) < 500: continue
            dist, _ = pt.query(p, distance_upper_bound=40); near = float((dist < 5).mean())
            if best is None or near > best[0]: best = (near, d, row)
    if best is None: print(n, 'no chart'); continue
    ok = best[0] >= 0.12 and float(best[2]['valid_share']) >= 0.5
    print(n, best[2]['chart_id'], 'valid', best[2]['valid_share'], 'overlap', round(best[0], 3), 'OK' if ok else 'drop')
    if ok: picks.append(dict(pos=n, chart=best[2]['chart_id'], valid=float(best[2]['valid_share']), overlap=round(best[0], 3), dir=best[1]))
json.dump(dict(seed=SEED, picks=picks), open(f'{O}/picks.json', 'w'), indent=1); print(len(picks), 'neighbours of', SEED)
