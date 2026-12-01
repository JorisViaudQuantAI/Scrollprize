"""Conservative CT input footprints in an explicitly identified L0 frame.

This utility supports only the explicit L0/linear/17-plane contract below. It
loads geometry, not CT or detector predictions. Footprints contain all source
indices with positive mathematical trilinear weights. Floating-point rounding
can make some of those weights zero in scipy, so this is a conservative support
set. Disjoint sets rule out shared input voxels under this sampling contract;
overlap triggers a conservative purge, not a claim of statistical dependence.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import math
import operator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RENDERER_SHA256 = "b928ba1e4e8155a88bea55844f27351089ce78abef0c8952856e3ef132145d25"


def _integer_triple(value, name, *, minimum):
    try:
        parts = tuple(value)
        if len(parts) != 3 or any(isinstance(v, (bool, np.bool_)) for v in parts):
            raise ValueError
        result = tuple(operator.index(v) for v in parts)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain exactly three integers") from None
    if min(result) < minimum:
        raise ValueError(f"{name} values must be >= {minimum}")
    if any(v > np.iinfo(np.int64).max for v in result):
        raise ValueError(f"{name} does not fit int64")
    return result


@dataclass(frozen=True)
class AcquisitionFrame:
    """An exact acquisition source and index lattice, declared by the caller.

    source must identify the complete acquisition (prefer an immutable URI or
    versioned acquisition identifier), not just the physical scroll. Aliases
    are deliberately not normalized: different declared sources are rejected.
    This validates identity metadata, not the contents of a remote source.
    """

    source: str
    shape_zyx: tuple[int, int, int]
    level: str
    axis_order: str = "zyx"

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("An explicit nonempty acquisition source is required")
        if self.source != self.source.strip():
            raise ValueError("Acquisition source must not have surrounding whitespace")
        if self.level != "0" or self.axis_order != "zyx":
            raise ValueError("Only the explicit L0 ZYX acquisition frame is supported")
        shape = _integer_triple(self.shape_zyx, "shape_zyx", minimum=1)
        if math.prod(shape) > np.iinfo(np.int64).max:
            raise ValueError("Linear acquisition indices would overflow int64")
        object.__setattr__(self, "shape_zyx", shape)

    def to_mapping(self):
        return {"source": self.source, "shape_zyx": list(self.shape_zyx),
                "level": self.level, "axis_order": self.axis_order}


@dataclass(frozen=True)
class VoxelFootprint:
    """Nonempty, sorted, unique source indices tied to an acquisition frame."""

    frame: AcquisitionFrame
    input: np.ndarray = field(repr=False)
    core: np.ndarray = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.frame, AcquisitionFrame):
            raise TypeError("Every footprint must carry an AcquisitionFrame")
        for role in ("input", "core"):
            values = np.asarray(getattr(self, role))
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"{role} indices must be a one-dimensional integer array")
            if not len(values):
                raise ValueError("An empty footprint cannot establish a leakage control")
            if np.any(values < 0) or np.any(values >= math.prod(self.frame.shape_zyx)):
                raise ValueError(f"{role} indices lie outside the declared acquisition")
            if np.any(values[1:] <= values[:-1]):
                raise ValueError(f"{role} indices must be sorted and unique")
            values = values.astype(np.int64, copy=True)
            values.flags.writeable = False
            object.__setattr__(self, role, values)
        if len(np.setdiff1d(self.core, self.input, assume_unique=True)):
            raise ValueError("Core footprint must be a subset of input footprint")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_renderer(path):
    path = Path(path)
    if sha256(path) != RENDERER_SHA256:
        raise ValueError("Renderer source differs from the verified native-render pin")
    spec = importlib.util.spec_from_file_location("pinned_renderer", path)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.cv2.setNumThreads(1)
    return renderer


def nonzero_neighbors(coords_zyx, block_shape_zyx, origin_zyx, shape_zyx):
    """Conservative support for scipy order=1, mode='constant', prefilter=False.

    coords are the actual block-relative coordinates handed to map_coordinates.
    Outside input means no CT contributor. Positive mathematical weights enter
    the footprint; scipy may round extremely small ones to zero. An integer
    coordinate consumes one index on that axis, not two. The result retains
    duplicate indices from different samples until footprint aggregation.
    """
    coords_zyx = np.asarray(coords_zyx)
    if (coords_zyx.ndim != 2 or coords_zyx.shape[1] != 3 or
            not np.issubdtype(coords_zyx.dtype, np.number) or
            np.iscomplexobj(coords_zyx)):
        raise ValueError("coords_zyx must be a real numeric array of shape (N, 3)")
    block_shape_zyx = _integer_triple(block_shape_zyx, "block_shape_zyx", minimum=1)
    origin_zyx = _integer_triple(origin_zyx, "origin_zyx", minimum=0)
    shape_zyx = _integer_triple(shape_zyx, "shape_zyx", minimum=1)
    if math.prod(shape_zyx) > np.iinfo(np.int64).max:
        raise ValueError("Linear acquisition indices would overflow int64")
    if any(o + b > s for o, b, s in zip(origin_zyx, block_shape_zyx, shape_zyx)):
        raise ValueError("Interpolation block must be inside the acquisition")
    shape = np.asarray(block_shape_zyx, dtype=np.int64)
    inside = np.isfinite(coords_zyx).all(1)
    inside &= ((coords_zyx >= 0) & (coords_zyx <= shape - 1)).all(1)
    q = coords_zyx[inside]
    if not len(q):
        return np.empty(0, dtype=np.int64), 0, int((~inside).sum())
    lower = np.floor(q).astype(np.int64)
    frac = q - lower
    origin = np.asarray(origin_zyx, dtype=np.int64)
    ny, nx = map(int, shape_zyx[1:])
    codes = []
    count = 0
    for delta in itertools.product((0, 1), repeat=3):
        # A lower neighbor has positive weight on every in-bounds axis;
        # upper neighbors exist only for axes whose fractional part is > 0.
        use = np.ones(len(q), dtype=bool)
        for axis, upper in enumerate(delta):
            if upper:
                use &= frac[:, axis] > 0
        v = lower[use] + np.asarray(delta, dtype=np.int64) + origin
        if not len(v):
            continue
        if np.any(v < 0) or np.any(v >= np.asarray(shape_zyx)):
            raise AssertionError("A positive-weight neighbor left the acquisition")
        codes.append((v[:, 0] * ny + v[:, 1]) * nx + v[:, 2])
        count += len(v)
    return np.concatenate(codes), count, int((~inside).sum())


def footprint(renderer, mesh_dir, meta, frame, window_xywh, core_size=128,
              real_mask_path=None):
    """Return (VoxelFootprint, stats, probes) for a model input and central core.

    Pixel-to-surface expressions, normal construction and block bounds are
    reproduced verbatim from the pinned renderer. Its read_tifxyz,
    grid_normals and fill_invalid functions are called directly. Full renderer
    tiles are used before the requested model window is selected, preserving
    block origins and the exact coordinates passed to scipy's interpolation.
    The receipt's volume source must equal the frame's complete source string.
    """
    if not isinstance(frame, AcquisitionFrame):
        raise TypeError("An explicit AcquisitionFrame is required")
    if meta.get("volume") != frame.source or meta.get("level") != frame.level:
        raise ValueError("Render receipt and footprint acquisition frame differ")
    if not isinstance(meta.get("flip_normals"), bool):
        raise ValueError("The render receipt must declare a boolean flip_normals")
    contract = {
        "level": "0", "layers": 17, "step_voxels": 1.0,
        "out_scale_px_per_voxel": 1.0, "px_offset": 0.5,
        "vox_offset": 0.0, "surface_interp": "linear",
        "volume_interp": "trilinear",
        "layer_offsets_along_normal": list(np.arange(-8., 9.)),
    }
    for key, value in contract.items():
        if meta.get(key) != value:
            raise ValueError(f"Unsupported or missing render contract {key}")
    shape_zyx = frame.shape_zyx
    pts, valid, (sx, sy), _ = renderer.read_tifxyz(str(mesh_dir))
    if list(meta["tifxyz_scale"]) != [sx, sy]:
        raise ValueError("Mesh scale does not match the render receipt")
    H, W = valid.shape
    S = meta["out_scale_px_per_voxel"]
    OW, OH = int(round(W / sx * S)), int(round(H / sy * S))
    if [OW, OH] != meta["canvas_wh"]:
        raise ValueError("Mesh canvas differs from the saved renderer")
    nrm, nok = renderer.grid_normals(pts, valid)
    if meta["flip_normals"]:
        nrm = -nrm
    ptsf = renderer.fill_invalid(pts, valid)
    nrmf = renderer.fill_invalid(nrm, valid & nok)
    vmask = valid.astype(np.float32)
    offs = (np.arange(meta["layers"]) - .5 * (meta["layers"] - 1)) * meta["step_voxels"]
    px_offset, vox_offset = meta["px_offset"], meta["vox_offset"]
    lvl_scale = 1.0
    wx, wy, ww, wh = map(int, window_xywh)
    if min(wx, wy) < 0 or wx + ww > OW or wy + wh > OH:
        raise ValueError("This version requires a window wholly inside the canvas")
    if ww != wh or core_size <= 0 or core_size > ww or (ww-core_size) % 2:
        raise ValueError("A centered square supervision core is required")
    cx, cy = wx + (ww-core_size)//2, wy + (wh-core_size)//2
    real_mask = None
    if real_mask_path is not None:
        real_mask = np.asarray(Image.open(real_mask_path)) > 0
        if real_mask.shape != (OH, OW):
            raise ValueError("Saved support mask shape mismatch")
    chunks = {"input": [], "core": []}
    stats = {k: {"valid_pixels": 0, "nonzero_contributions": 0,
                 "outside_acquisition_samples": 0} for k in chunks}
    sample_probes = []
    # T=256 is part of this pinned sampling contract, not an adaptive setting.
    T = 256
    for ty in range((wy//T)*T, wy+wh, T):
        for tx in range((wx//T)*T, wx+ww, T):
            h, w = min(T, OH-ty), min(T, OW-tx)
            gu = ((np.arange(w, dtype=np.float32) + tx + px_offset) * (sx / S))[None, :].repeat(h, 0)
            gv = ((np.arange(h, dtype=np.float32) + ty + px_offset) * (sy / S))[:, None].repeat(w, 1)
            m = cv2.remap(vmask, gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
            if real_mask is not None and not np.array_equal(m, real_mask[ty:ty+h, tx:tx+w]):
                raise AssertionError("Reconstructed support differs from real CT render")
            if not m.any():
                continue
            P = cv2.remap(ptsf, gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            N = cv2.remap(nrmf, gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
            P = P[m] * lvl_scale + vox_offset
            N = N[m]
            ext = np.abs(offs).max() * lvl_scale + 2
            lo = np.floor(P.min(0) - ext).astype(int)[::-1]
            hi = np.ceil(P.max(0) + ext).astype(int)[::-1] + 1
            # Exact clipping from RemoteZarrArray.read_box; no CT is read.
            lo = [max(0, int(l)) for l in lo]
            hi = [min(s, int(hh)) for s, hh in zip(shape_zyx, hi)]
            if any(hh <= l for l, hh in zip(lo, hi)):
                raise ValueError("Window is wholly outside the CT; no real support")
            org = tuple(lo)
            block_shape = tuple(hh-l for l, hh in zip(lo, hi))
            y, x = np.where(m)
            x, y = x+tx, y+ty
            selectors = {
                "input": (x >= wx)&(x < wx+ww)&(y >= wy)&(y < wy+wh),
                "core": (x >= cx)&(x < cx+core_size)&(y >= cy)&(y < cy+core_size),
            }
            tile_chunks = {k: [] for k in chunks}
            for name, select in selectors.items():
                stats[name]["valid_pixels"] += int(select.sum())
            for o in offs:
                q = P + (o * lvl_scale) * N
                coords = np.stack([q[:, 2] - org[0], q[:, 1] - org[1], q[:, 0] - org[2]])
                for name, select in selectors.items():
                    codes, n, outside = nonzero_neighbors(coords[:, select].T, block_shape, org, shape_zyx)
                    tile_chunks[name].append(codes)
                    stats[name]["nonzero_contributions"] += n
                    stats[name]["outside_acquisition_samples"] += outside
                if len(sample_probes) < 8 and selectors["input"].any():
                    sample_probes.append(coords[:, selectors["input"]][:, 0].tolist())
            for name in chunks:
                chunks[name].append(np.unique(np.concatenate(tile_chunks[name])))
    footprints = {}
    for name in chunks:
        footprints[name] = np.unique(np.concatenate(chunks[name])) if chunks[name] else np.empty(0, np.int64)
        stats[name]["unique_voxels"] = len(footprints[name])
        stats[name]["sorted_indices_sha256"] = hashlib.sha256(footprints[name].tobytes()).hexdigest()
    if not stats["input"]["valid_pixels"] or not stats["core"]["valid_pixels"]:
        raise ValueError("An empty footprint cannot serve as a leakage control")
    if len(np.setdiff1d(footprints["core"], footprints["input"], assume_unique=True)):
        raise AssertionError("Central core footprint is not a subset of model input")
    tied = VoxelFootprint(frame=frame, input=footprints["input"], core=footprints["core"])
    return tied, stats, sample_probes


def compare(a, b):
    """Conservatively purge overlapping inputs only in the same declared frame.

    Different scans of one scroll, registration transforms, source aliases and
    differently shaped grids require separate registration work. They must not
    be labeled disjoint by comparing their integer index codes here.
    """
    if not isinstance(a, VoxelFootprint) or not isinstance(b, VoxelFootprint):
        raise TypeError("Comparison requires two frame-bearing VoxelFootprint objects")
    if a.frame != b.frame:
        raise ValueError("Different acquisition sources, shapes or levels cannot be compared")
    out = {"frame": a.frame.to_mapping(), "support": "conservative trilinear CT input indices"}
    for role in ("core", "input"):
        av, bv = getattr(a, role), getattr(b, role)
        shared = np.intersect1d(av, bv, assume_unique=True)
        out[role] = {
            "shared_voxels": len(shared),
            "fraction_of_a": len(shared)/len(av),
            "fraction_of_b": len(shared)/len(bv),
            "first_shared_indices": shared[:10].tolist(),
        }
    out["purge_train_window"] = out["input"]["shared_voxels"] > 0
    out["claim"] = ("overlapping conservative CT input footprints" if out["purge_train_window"]
                    else "no shared CT input voxel under this declared sampling contract")
    return out
