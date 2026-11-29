"""core_lib.py - radial lines, ridge crossings, award-mesh scoring."""
import json
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def load_tifxyz(d):
    X = np.stack([tifffile.imread(f"{d}/{c}.tif").astype(np.float64) for c in "xyz"], -1)
    valid = (X[..., 2] > 0) & np.all(np.isfinite(X), -1) & (X[..., 0] > 0)
    return X, valid


class MeshScorer:
    """point-to-plane distance to a tifxyz mesh (upsampled by `up` with bilinear interpolation)."""

    def __init__(self, d, up=4):
        X, v = load_tifxyz(d)
        self.X, self.v = X, v
        Xu = np.stack([ndi.zoom(np.where(v, X[..., k], 0), up, order=1) for k in range(3)], -1)
        vu = ndi.zoom(v.astype(np.float32), up, order=1) > 0.999
        du = np.gradient(Xu, axis=0); dv = np.gradient(Xu, axis=1)
        nrm = np.cross(du, dv); nl = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = nrm / np.maximum(nl, 1e-9)
        # interior only (gradient valid)
        vi = ndi.binary_erosion(vu, iterations=1)
        self.P = Xu[vi]; self.N = nrm[vi]
        self.tree = cKDTree(self.P)
        self.lat_max = 10.0

    def dist(self, pts):
        """signed point-to-plane distance (nan where the foot is off the mesh)"""
        pts = np.asarray(pts, float).reshape(-1, 3)
        dd, idx = self.tree.query(pts, k=1)
        q = self.P[idx]; nn = self.N[idx]
        s = np.einsum("ij,ij->i", pts - q, nn)
        lat = np.sqrt(np.maximum(dd ** 2 - s ** 2, 0))
        s[lat > self.lat_max] = np.nan
        return s


def load_umb(path):
    u = json.load(open(path))["control_points"]
    U = np.array([[p["x"], p["y"], p["z"]] for p in u], float)
    return U[np.argsort(U[:, 2])]


def umb_at(U, z):
    return np.array([np.interp(z, U[:, 2], U[:, 0]), np.interp(z, U[:, 2], U[:, 1])])


def ray_crossings(store, axis_xy, z, direction, t_max, step=0.5):
    """sample m7 along the ray axis + t*dir at height z; return t samples, profile, crossing list."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d)
    t = np.arange(0, t_max, step)
    xs = axis_xy[0] + t * d[0]; ys = axis_xy[1] + t * d[1]
    prof = store.sample(np.c_[np.full_like(xs, z), ys, xs]) > 0
    dd = np.diff(np.r_[0, prof.astype(np.int8), 0])
    s = np.nonzero(dd == 1)[0]; e = np.nonzero(dd == -1)[0]
    cr = []
    for a, b in zip(s, e):
        tc = t[a] + (b - a - 1) * step / 2
        cr.append(dict(t=float(tc), width=float((b - a) * step),
                       xyz=[float(axis_xy[0] + tc * d[0]), float(axis_xy[1] + tc * d[1]), float(z)]))
    return t, prof, cr
