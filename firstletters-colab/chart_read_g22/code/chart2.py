"""chart2.py - local chart builder v2 (CPU, numpy/scipy).

Changes against v1 (chart.py), each aimed at a v1 failure mode:
 1. curvature: no global tangent plane.  Each frontier cell is predicted from the valid/bridged cells already done
    within PRED_R cells by a least-squares affine map (i, j) -> xyz; the predicted point is its value at the cell and
    the local normal is the cross product of its two tangent columns (locally updated frame).  The m7 is searched
    along that local normal (+-SEARCH), the run nearest the prediction accepted within CONT voxels.
 2. bridging: a cell with no acceptable run (lost) or a merged run gets the predicted position and is flagged
    'bridged' if the chain of bridged cells leading to it is at most MAX_BRIDGE cells long; otherwise it is lost.
 3. robust height field: after growth, each coordinate is median-filtered (MED x MED over valid cells); a cell whose
    offset from the filtered surface along its normal exceeds OUTLIER voxels is an outlier: it is re-snapped to the
    nearest m7 run within +-RESNAP of the filtered point, or made invalid if there is none.
 4. flattening and distortion are done outside (flat.py, ARAP from the public repo).
States: 1 snapped, 5 bridged, 2 lost, 4 unreached, 6 outlier dropped.
"""
import time
import numpy as np
from scipy import ndimage as ndi
from chart import structure_normal, frame, runs_1d

P2 = dict(STEP=6, HALF=89, PRED_R=3, SEARCH=8, CONT=3.0, MERGE_LEN=8, MAX_BRIDGE=3, MED=5, OUTLIER=2.0, RESNAP=2,
          ST_BOX=24, ST_SIG_G=1.5, ST_SIG_T=6.0)


def _pick(store, base, nrm, offs, cont, merge_len):
    """base (M,3) predicted points, nrm (M,3) -> (offset or nan, merged flag)"""
    pts = base[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    prof = store.sample(pts.reshape(-1, 3)[:, ::-1]).reshape(len(base), len(offs)) > 0
    out = np.full(len(base), np.nan); merged = np.zeros(len(base), bool)
    for k, runs in enumerate(runs_1d(prof)):
        best = None
        for a, b in runs:
            c = (a + b - 1) / 2.0 + offs[0]
            if best is None or abs(c) < abs(best[0]): best = (c, b - a, a, b)
        if best is None or abs(best[0]) > cont: continue
        c, L, a, b = best
        if L > merge_len or (a == 0 and b == len(offs)): merged[k] = True; continue
        out[k] = c
    return out, merged


def build_chart2(store, seed, radial, p=P2):
    t0 = time.process_time(); w0 = time.time()
    seed = np.asarray(seed, float)
    n0, coher = structure_normal(store, seed, radial, p)
    t1, t2 = frame(n0)
    H, S, R = p["HALF"], p["STEP"], p["PRED_R"]
    N = 2 * H + 1
    X = np.zeros((N, N, 3)); NR = np.zeros((N, N, 3))
    state = np.zeros((N, N), np.int8); bdepth = np.zeros((N, N), np.int16)
    offs = np.arange(-p["SEARCH"], p["SEARCH"] + 1).astype(float)
    ii, jj = np.mgrid[0:N, 0:N]
    ring = np.maximum(abs(ii - H), abs(jj - H))
    c, mg = _pick(store, seed[None], n0[None], offs, p["CONT"], p["MERGE_LEN"])
    if np.isnan(c[0]):
        state[:] = 4
    else:
        X[H, H] = seed + c[0] * n0; NR[H, H] = n0; state[H, H] = 1
    for k in range(1, H + 1):
        if state[H, H] != 1: break
        cells = np.argwhere(ring == k)
        base = np.full((len(cells), 3), np.nan); nrm = np.zeros((len(cells), 3)); dep = np.zeros(len(cells), int)
        for m, (ci, cj) in enumerate(cells):
            i0, i1, j0, j1 = max(ci - R, 0), min(ci + R + 1, N), max(cj - R, 0), min(cj + R + 1, N)
            st = state[i0:i1, j0:j1]
            sub = ((st == 1) | (st == 5)) & (ring[i0:i1, j0:j1] < k)
            if not sub.any(): continue
            a, b = np.nonzero(sub); di = a + i0 - ci; dj = b + j0 - cj
            pv = X[i0:i1, j0:j1][sub]
            w = np.where(st[sub] == 1, 1.0, 0.3)
            dep[m] = bdepth[i0:i1, j0:j1][sub].min()
            if len(pv) >= 3 and np.ptp(di) > 0 and np.ptp(dj) > 0:
                A = np.c_[np.ones(len(di)), di, dj] * w[:, None]
                coef = np.linalg.lstsq(A, pv * w[:, None], rcond=None)[0]
                base[m] = coef[0]
                nn = np.cross(coef[1], coef[2]); ln = np.linalg.norm(nn)
                nb = NR[i0:i1, j0:j1][sub].mean(0)
                if ln > 1e-6:
                    nn /= ln
                    if np.dot(nn, nb) < 0: nn = -nn
                    nrm[m] = nn
                else:
                    nrm[m] = nb / max(np.linalg.norm(nb), 1e-9)
            else:  # too few neighbours: nearest one + global-frame step
                q = np.argmin(di ** 2 + dj ** 2)
                base[m] = pv[q] - di[q] * S * t1 - dj[q] * S * t2
                nb = NR[i0:i1, j0:j1][sub][q]; nrm[m] = nb
        ok = ~np.isnan(base[:, 0])
        state[cells[~ok, 0], cells[~ok, 1]] = 4
        if not ok.any(): continue
        c2 = cells[ok]
        off, merged = _pick(store, base[ok], nrm[ok], offs, p["CONT"], p["MERGE_LEN"])
        good = ~np.isnan(off)
        X[c2[:, 0], c2[:, 1]] = base[ok] + np.nan_to_num(off)[:, None] * nrm[ok]
        NR[c2[:, 0], c2[:, 1]] = nrm[ok]
        dd = dep[ok] + 1
        br = ~good & (dd <= p["MAX_BRIDGE"])
        st = np.where(good, 1, np.where(br, 5, 2)).astype(np.int8)
        state[c2[:, 0], c2[:, 1]] = st
        bdepth[c2[:, 0], c2[:, 1]] = np.where(good, 0, dd)
    state[state == 0] = 4
    # robust pass: median filter each coordinate over valid cells, re-snap outliers
    val = (state == 1) | (state == 5)
    M = p["MED"]
    Xf = np.empty_like(X)
    for d in range(3):
        a = np.where(val, X[..., d], np.nan)
        Xf[..., d] = ndi.generic_filter(a, np.nanmedian, size=M, mode="constant", cval=np.nan) if False else _nanmed(a, M)
    dev = np.einsum("ijk,ijk->ij", X - Xf, NR)
    outl = (state == 1) & (np.abs(dev) > p["OUTLIER"]) & np.isfinite(dev)
    n_out_before = int(outl.sum())
    if outl.any():
        idx = np.argwhere(outl)
        rs = np.arange(-p["RESNAP"], p["RESNAP"] + 1).astype(float)
        off, merged = _pick(store, Xf[idx[:, 0], idx[:, 1]], NR[idx[:, 0], idx[:, 1]], rs, p["RESNAP"], p["MERGE_LEN"])
        g = ~np.isnan(off)
        X[idx[g, 0], idx[g, 1]] = Xf[idx[g, 0], idx[g, 1]] + off[g, None] * NR[idx[g, 0], idx[g, 1]]
        state[idx[~g, 0], idx[~g, 1]] = 6
    # bridged cells: smooth position = filtered surface
    bmask = (state == 5) & np.all(np.isfinite(Xf), -1)
    X[bmask] = Xf[bmask]
    val = (state == 1) | (state == 5)
    lab, _ = ndi.label(val)
    conn = val & (lab == lab[H, H]) if val[H, H] else np.zeros_like(val)
    XYZ = np.where(conn[..., None], X, 0.0).astype(np.float32)
    nv = max(int(conn.sum()), 1)
    res = dict(xyz=XYZ, valid=conn, state=state, nrm=NR.astype(np.float32), seed=seed, n0=n0, coherence=coher,
               params=dict(p), cpu_s=time.process_time() - t0, wall_s=time.time() - w0,
               valid_share=float(conn.mean()), bridged_share=float(((state == 5) & conn).sum() / nv),
               outlier_share_before=float(n_out_before / nv), dropped_outliers=int((state == 6).sum()),
               share_lost=float((state == 2).mean()), share_unreached=float((state == 4).mean()))
    return res


def _nanmed(a, M):
    """nan-median filter M x M via stacked shifts (fast enough for 179^2)"""
    r = M // 2
    pad = np.pad(a, r, constant_values=np.nan)
    st = np.stack([pad[i:i + a.shape[0], j:j + a.shape[1]] for i in range(M) for j in range(M)], 0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(st, 0)
