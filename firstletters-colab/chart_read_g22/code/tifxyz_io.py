"""tifxyz_io.py - write a flattened chart as a tifxyz directory (renderer convention: float32 x/y/z, -1 invalid;
zlib + floating-point predictor, coordinates quantised to 1/16 voxel, so a set of 9 charts packs to ~1.3 MB)."""
import json, os
import numpy as np, tifffile


def write_tifxyz(d, P, valid, step, uuid, extra=None):
    os.makedirs(d, exist_ok=True)
    # crop to the bbox of valid cells
    r = np.nonzero(valid.any(1))[0]; c = np.nonzero(valid.any(0))[0]
    P = P[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; valid = valid[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    for i, n in enumerate("xyz"):
        a = np.where(valid, np.round(P[..., i] * 16) / 16, -1).astype(np.float32)  # 1/16 voxel quantisation
        tifffile.imwrite(f"{d}/{n}.tif", a, compression="zlib", predictor=3)
    m = dict(uuid=uuid, name=uuid, type="seg", format="tifxyz", scale=[1.0 / step, 1.0 / step])
    v = P[valid]
    m["bbox"] = [v.min(0).tolist(), v.max(0).tolist()]
    if extra: m.update(extra)
    json.dump(m, open(f"{d}/meta.json", "w"), indent=1)
    return P.shape[:2]
