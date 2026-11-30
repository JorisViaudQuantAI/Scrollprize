#!/usr/bin/env python3
"""chart_geom.py (PRIVATE): for every bulk chart with valid >= 0.6, the incidence of the radial line on the sheet and the TRUE spacing to
the neighbouring sheets (spacing along the line x |cos incidence|). Writes out/blind_elig2/geom.json {scroll:chart_id -> {...}}."""
import csv, glob, json, os, numpy as np, tifffile
R = '/home/user/vesuvius/core/out/blind_elig2'; G = {}
for mf in sorted(glob.glob(f'{R}/*/*/manifest.tsv')):
    L = os.path.dirname(mf); S = L.split('/')[-2]; th = np.radians(float(L.split('_t')[-1])); d = np.array([np.cos(th), np.sin(th), 0.0])
    for r in csv.DictReader(open(mf), delimiter='\t'):
        if float(r['valid_share']) < 0.6: continue
        p = f"{L}/{r['tifxyz_dir']}"
        try: g = np.stack([tifffile.imread(f'{p}/{c}.tif').astype(np.float64) for c in 'xyz'], -1)
        except Exception: continue
        m = g[..., 2] > 0; H, W = m.shape; ns = []
        for i in range(H // 2 - 30, H // 2 + 31, 10):
            for j in range(W // 2 - 30, W // 2 + 31, 10):
                if 2 <= i < H - 2 and 2 <= j < W - 2 and m[i - 2:i + 3, j - 2:j + 3].all():
                    n = np.cross(g[i + 2, j] - g[i - 2, j], g[i, j + 2] - g[i, j - 2]); ns.append(n / (np.linalg.norm(n) + 1e-9))
        if len(ns) < 5: continue
        ns = np.array(ns); ns *= np.sign(ns @ ns[0])[:, None]; n = ns.mean(0); n /= np.linalg.norm(n)
        c = abs(float(n @ d)); sep = float(r['sep_min_vox']) if r['sep_min_vox'] not in ('', 'nan') else float('nan')
        G[f"{S}:{r['chart_id']}"] = dict(line=os.path.basename(L), idx=int(r['crossing_idx']), radius=float(r['radius_vox']), valid=float(r['valid_share']),
                                          cosinc=round(c, 3), sep_line=sep, sep_true=round(sep * c, 1), flat=round(float(np.linalg.norm(ns.mean(0))), 3))
json.dump(G, open(f'{R}/geom.json', 'w'))
import collections
by = collections.defaultdict(list)
for k, v in G.items(): by[k.split(':')[0]].append(v['sep_true'])
for s, v in by.items():
    v = np.array(v); v = v[np.isfinite(v)]; print(s, len(v), 'sep_true pct 10/50/90', np.percentile(v, [10, 50, 90]).round(1), 'share>=20', round(float((v >= 20).mean()), 2), 'share>=30', round(float((v >= 30).mean()), 2))
