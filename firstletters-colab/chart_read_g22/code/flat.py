"""flat.py - ARAP flattening of a chart (public repo flattener, imported read-only) + gridq shear statistic."""
import sys, time
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>/gemini_lane")
import arap_flatten_tifxyz as AF  # noqa: E402

K_SHEAR_MM = 1.5   # gridq.py: shear between grid axes spanning 8 cells of 20 voxels (~1.5 mm); same span here


def shear_stats(P, ok, step, um):
    """gridq.py shear8 formula with the axis span set to ~1.5 mm"""
    k = max(2, int(round(K_SHEAR_MM * 1000 / um / step)))
    A = P[:-k, k:] - P[:-k, :-k]; B = P[k:, :-k] - P[:-k, :-k]
    mk = ok[:-k, :-k] & ok[:-k, k:] & ok[k:, :-k]
    if mk.sum() < 10: return dict(k=k, n=int(mk.sum()), shear_le8=0.0, shear_p95=None)
    ca = (A * B).sum(-1) / np.maximum(np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1), 1e-9)
    sh = 90 - np.degrees(np.arccos(np.clip(ca, -1, 1)))
    return dict(k=k, n=int(mk.sum()), shear_le8=float((np.abs(sh[mk]) <= 8).mean()),
                shear_p95=float(np.percentile(np.abs(sh[mk]), 95)))


def flatten(xyz, valid, step_in, um, step_out=4.0, iters=30):
    t0 = time.process_time()
    r = AF.arap_flatten_grid(xyz.astype(np.float64), valid, spacing_vx=float(step_in), iters=iters)
    P, ok = r["points"], r["valid"]
    f = step_in / step_out
    Pz = np.stack([ndi.zoom(np.where(ok, P[..., d], 0), f, order=1) for d in range(3)], -1)
    okz = ndi.zoom(ok.astype(np.float32), f, order=1) > 0.999
    Pz[~okz] = -1
    st_in = shear_stats(np.where(ok[..., None], P, 0), ok, step_in, um)
    st = shear_stats(Pz, okz, step_out, um)
    return dict(points=Pz.astype(np.float32), valid=okz, shear=st, shear_native=st_in,
                flipped_pct=r["solver"]["flipped_pct"], kept=r["solver"]["kept_vertices"],
                arap_wall_s=r["solver"]["wall_seconds"], cpu_s=time.process_time() - t0)
