"""chart.py - local chart builder on the m7 surface prediction (CPU, numpy/scipy only).

build_chart(store, seed_xyz, radial_dir) -> dict with x, y, z grids (0 = invalid), valid mask, h, frame, params.

Method
  1. normal: structure tensor of the (binary) m7 in a 49^3 box around the seed (Gaussian gradient sigma 1.5,
     tensor smoothing sigma 6); normal = eigenvector of the largest eigenvalue, oriented along the radial direction.
  2. frame: t1 = z axis projected on the tangent plane (u), t2 = n x t1 (v).
  3. growth: cells on a square grid (step STEP voxels, half-size HALF cells) are processed ring by ring
     (Chebyshev distance from the centre).  For a cell, the predicted height hp is the least-squares plane through the
     valid cells already done within radius PRED_R cells (fallback: their mean).  The m7 is sampled along the normal
     at hp + [-SEARCH, SEARCH]; runs of foreground are found; the run whose centre is nearest to hp is taken if its
     centre is within CONT voxels of hp (continuity constraint), else the cell is 'lost'.  A run longer than
     MERGE_LEN voxels (or one touching the window border on both sides) is a merged sheet: the cell is marked
     'merged' and does not propagate.  A cell with no valid done neighbour within PRED_R is 'unreached'.
"""
import time
import numpy as np
from scipy import ndimage as ndi

P = dict(STEP=6, HALF=89, PRED_R=2, SEARCH=8, CONT=3.0, MERGE_LEN=8, ST_BOX=24, ST_SIG_G=1.5, ST_SIG_T=6.0)


def structure_normal(store, seed, radial, p=P):
    x, y, z = [int(round(c)) for c in seed]
    b = p["ST_BOX"]
    blk = store.box(z - b, z + b + 1, y - b, y + b + 1, x - b, x + b + 1).astype(np.float32)
    blk = (blk > 0).astype(np.float32)
    g = [ndi.gaussian_filter(blk, p["ST_SIG_G"], order=o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]  # dz, dy, dx
    T = np.empty((3, 3))
    w = np.zeros_like(blk); w[b, b, b] = 1; w = ndi.gaussian_filter(w, p["ST_SIG_T"])
    for i in range(3):
        for j in range(3):
            T[i, j] = (g[i] * g[j] * w).sum()
    ev, V = np.linalg.eigh(T)
    nzyx = V[:, -1]
    n = np.array([nzyx[2], nzyx[1], nzyx[0]])  # x, y, z
    if np.dot(n, radial) < 0: n = -n
    coher = (ev[-1] - ev[-2]) / max(ev[-1], 1e-9)
    return n / np.linalg.norm(n), float(coher)


def frame(n):
    ez = np.array([0., 0., 1.])
    t1 = ez - np.dot(ez, n) * n
    if np.linalg.norm(t1) < 0.3:
        t1 = np.array([1., 0, 0]) - n[0] * n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return t1, t2


def runs_1d(prof):
    """prof (M, K) bool -> list per row of (start, end) index runs"""
    d = np.diff(np.pad(prof.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    out = [[] for _ in range(len(prof))]
    r, s = np.nonzero(d == 1)
    r2, e = np.nonzero(d == -1)
    for i, a, bb in zip(r, s, e):
        out[i].append((a, bb))  # [a, bb)
    return out


def build_chart(store, seed, radial, p=P, verbose=False):
    t0 = time.process_time(); w0 = time.time()
    seed = np.asarray(seed, float)
    n, coher = structure_normal(store, seed, radial, p)
    t1, t2 = frame(n)
    H, S = p["HALF"], p["STEP"]
    N = 2 * H + 1
    h = np.full((N, N), np.nan)
    state = np.zeros((N, N), np.int8)  # 0 todo, 1 valid, 2 lost, 3 merged, 4 unreached
    runlen = np.zeros((N, N), np.float32)
    offs = np.arange(-p["SEARCH"], p["SEARCH"] + 1)
    ii, jj = np.mgrid[0:N, 0:N]
    ring = np.maximum(abs(ii - H), abs(jj - H))
    R = p["PRED_R"]

    def sample_cells(cells, hp):
        # cells (M,2) grid idx; hp (M,) predicted height -> profile (M, K) along n
        u = (cells[:, 0] - H) * S; v = (cells[:, 1] - H) * S
        base = seed[None] + u[:, None] * t1[None] + v[:, None] * t2[None]
        pts = base[:, None, :] + (hp[:, None] + offs[None, :])[..., None] * n[None, None, :]
        flat = pts.reshape(-1, 3)
        vals = store.sample(flat[:, ::-1])
        return vals.reshape(len(cells), len(offs)) > 0

    def pick(cells, hp):
        prof = sample_cells(cells, hp)
        rr = runs_1d(prof)
        out_h = np.full(len(cells), np.nan); st = np.full(len(cells), 2, np.int8); rl = np.zeros(len(cells))
        for k, runs in enumerate(rr):
            best = None
            for a, b in runs:
                c = (a + b - 1) / 2.0 + offs[0]
                L = b - a
                if best is None or abs(c) < abs(best[0]): best = (c, L, a, b)
            if best is None: continue
            c, L, a, b = best
            if abs(c) > p["CONT"]: continue
            if L > p["MERGE_LEN"] or (a == 0 and b == len(offs)):
                st[k] = 3; rl[k] = L; continue
            out_h[k] = hp[k] + c; st[k] = 1; rl[k] = L
        return out_h, st, rl

    # centre
    hc, sc, rc = pick(np.array([[H, H]]), np.array([0.0]))
    h[H, H] = hc[0]; state[H, H] = sc[0]; runlen[H, H] = rc[0]
    if sc[0] != 1:
        state[state == 0] = 4
    for k in range(1, H + 1):
        if not (state == 1).any(): break
        cells = np.argwhere(ring == k)
        hp = np.full(len(cells), np.nan)
        for m, (ci, cj) in enumerate(cells):
            i0, i1, j0, j1 = max(ci - R, 0), min(ci + R + 1, N), max(cj - R, 0), min(cj + R + 1, N)
            sub = state[i0:i1, j0:j1] == 1
            sub &= ring[i0:i1, j0:j1] < k
            if not sub.any(): continue
            a, b = np.nonzero(sub)
            hv = h[i0:i1, j0:j1][sub]
            if len(hv) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
                A = np.c_[np.ones(len(a)), a + i0 - ci, b + j0 - cj]
                coef = np.linalg.lstsq(A, hv, rcond=None)[0]
                hp[m] = coef[0]
            else:
                hp[m] = hv.mean()
        ok = ~np.isnan(hp)
        state[cells[~ok, 0], cells[~ok, 1]] = 4
        if ok.any():
            c2 = cells[ok]
            hh, st, rl = pick(c2, hp[ok])
            h[c2[:, 0], c2[:, 1]] = hh; state[c2[:, 0], c2[:, 1]] = st; runlen[c2[:, 0], c2[:, 1]] = rl
    state[state == 0] = 4
    valid = state == 1
    lab, _ = ndi.label(valid)
    conn = valid & (lab == lab[H, H]) if valid[H, H] else np.zeros_like(valid)
    u = (ii - H) * S; v = (jj - H) * S
    hz = np.where(conn, h, 0.0)
    XYZ = seed[None, None] + u[..., None] * t1 + v[..., None] * t2 + hz[..., None] * n
    XYZ[~conn] = 0
    res = dict(xyz=XYZ.astype(np.float32), valid=conn, state=state, h=np.where(conn, h, np.nan), runlen=runlen,
               n=n, t1=t1, t2=t2, seed=seed, coherence=coher, params=dict(p),
               cpu_s=time.process_time() - t0, wall_s=time.time() - w0)
    res.update(gate(res))
    return res


def gate(c):
    p = c["params"]; S = p["STEP"]
    v = c["valid"]; h = c["h"]
    out = {}
    out["valid_share"] = float(v.mean())
    # second-difference residuals
    res = []
    for ax in (0, 1):
        a = np.roll(h, 1, ax); b = np.roll(h, -1, ax)
        r = np.abs(h - (a + b) / 2)
        m = v & np.roll(v, 1, ax) & np.roll(v, -1, ax)
        sl = [slice(None)] * 2; sl[ax] = slice(1, -1)
        m2 = np.zeros_like(m); m2[tuple(sl)] = m[tuple(sl)]
        res.append(r[m2])
    res = np.concatenate(res) if len(res) else np.array([])
    out["max_resid"] = float(res.max()) if res.size else 0.0
    out["n_resid_gt3"] = int((res > 3).sum())
    dh = []
    for ax in (0, 1):
        d = np.abs(np.diff(h, axis=ax)); dh.append(d[~np.isnan(d)])
    dh = np.concatenate(dh)
    out["max_dh"] = float(dh.max()) if dh.size else 0.0
    # slopes / shear / stretch
    hu = np.gradient(np.where(v, h, np.nan), axis=0) / S
    hv = np.gradient(np.where(v, h, np.nan), axis=1) / S
    good = v & ~np.isnan(hu) & ~np.isnan(hv)
    hu, hv = hu[good], hv[good]
    cosang = hu * hv / np.sqrt((1 + hu ** 2) * (1 + hv ** 2))
    shear = np.degrees(np.abs(np.arcsin(np.clip(cosang, -1, 1))))
    stretch = np.sqrt(1 + hu ** 2 + hv ** 2)
    out["shear_ok_share"] = float((shear <= 8).mean()) if shear.size else 0.0
    out["stretch_ok_share"] = float((stretch <= 1.25).mean()) if stretch.size else 0.0
    out["stretch_median"] = float(np.median(stretch)) if stretch.size else np.nan
    st = c["state"]
    for k, nm in ((2, "lost"), (3, "merged"), (4, "unreached")):
        out[f"share_{nm}"] = float((st == k).mean())
    out["gate_valid"] = out["valid_share"] >= 0.60
    out["gate_jump"] = out["n_resid_gt3"] == 0
    out["gate_shear"] = out["shear_ok_share"] >= 0.80
    out["gate_stretch"] = out["stretch_ok_share"] >= 0.90
    out["gate_pass"] = bool(out["gate_valid"] and out["gate_jump"] and out["gate_shear"] and out["gate_stretch"])
    return out
