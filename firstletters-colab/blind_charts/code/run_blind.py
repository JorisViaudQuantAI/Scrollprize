"""run_blind.py - BLIND producer of radial-core charts (v1 builder). Knows nothing about awarded surfaces.

usage: run_blind.py SCROLL VOLUME_ID Z THETA_DEG R0 R1 OUTDIR [--umb UMB_JSON|auto] [--um 9.362] [--max-charts N]

Walks the radial line from the umbilicus at height Z (level-0 voxels) and angle THETA (degrees, x axis = 0, towards +y
= 90) over radii [R0, R1] (voxels; R1 may be 'auto' = half the scroll radius along this line), finds every m7 ridge
crossing, builds one 10 x 10 mm chart per crossing with the v1 builder (chart.py) and writes
  OUTDIR/<chart_id>/{x,y,z}.tif + meta.json   (tifxyz, -1 = invalid, scale 1/6)
  OUTDIR/manifest.tsv                         (one row per crossing that got a chart)
  OUTDIR/run.json                             (arguments, parameters, line, crossings)
It never opens award meshes, winner files, distance tables or keys, and refuses paths that look like one.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

FORBIDDEN = ("win", "winner", "sealed", "key", "brkzak")


def guard(argv):
    for a in argv:
        low = a.lower()
        for f in FORBIDDEN:
            if f in low:
                sys.exit(f"run_blind: refused, argument {a!r} contains {f!r} (blind mode takes no award/truth input)")


guard(sys.argv[1:])

from chunkstore import Store, CACHE   # noqa: E402  (m7 reader; anonymous public-bucket GETs)
from chart import build_chart, P      # noqa: E402  (v1 builder + v1 gate)
from tifxyz_io import write_tifxyz    # noqa: E402

M7_PRED = "surface-20260413222639-surface-m7-L0-th0.2.zarr"


def m7_key(scroll, vid):
    return f"{scroll}/representations/predictions/surfaces/{vid}-{M7_PRED}"


def load_umb(path):
    u = json.load(open(path))["control_points"]
    U = np.array([[p["x"], p["y"], p["z"]] for p in u], float)
    return U[np.argsort(U[:, 2])]


def auto_axis(scroll, vid, z):
    """scroll axis at height z: centroid of the filled m7 footprint on a level-3 slice"""
    from scipy import ndimage as ndi
    s = Store(m7_key(scroll, vid), 3)
    zz = int(z // 8)
    a = s.box(zz, zz + 1, 0, s.shape[1], 0, s.shape[2])[0] > 0
    m = ndi.binary_fill_holes(ndi.binary_closing(a, iterations=6))
    lab, n = ndi.label(m)
    if n == 0: sys.exit("auto axis: no m7 at this height")
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    yy, xx = np.nonzero(big)
    return np.array([xx.mean() * 8 + 4, yy.mean() * 8 + 4]), "auto: centroid of filled m7 footprint, level 3"


def crossings(store, axis_xy, z, d, r0, r1, step=0.5):
    t = np.arange(r0, r1, step)
    xs = axis_xy[0] + t * d[0]; ys = axis_xy[1] + t * d[1]
    prof = store.sample(np.c_[np.full_like(xs, z), ys, xs]) > 0
    dd = np.diff(np.r_[0, prof.astype(np.int8), 0])
    s = np.nonzero(dd == 1)[0]; e = np.nonzero(dd == -1)[0]
    out = []
    for a, b in zip(s, e):
        tc = t[a] + (b - a - 1) * step / 2
        out.append(dict(r=float(tc), width=float((b - a) * step),
                        xyz=[float(axis_xy[0] + tc * d[0]), float(axis_xy[1] + tc * d[1]), float(z)]))
    return out


def edge_radius(store, axis_xy, z, d, rmax=6000):
    """last m7 foreground along the ray (coarse: level-0 samples every 4 voxels)"""
    t = np.arange(0, rmax, 4.0)
    xs = axis_xy[0] + t * d[0]; ys = axis_xy[1] + t * d[1]
    ok = (xs >= 0) & (ys >= 0) & (xs < store.shape[2]) & (ys < store.shape[1])
    t, xs, ys = t[ok], xs[ok], ys[ok]
    prof = store.sample(np.c_[np.full_like(xs, z), ys, xs]) > 0
    return float(t[np.nonzero(prof)[0].max()]) if prof.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    for a in ("scroll", "vid", "z", "theta", "r0", "r1", "outdir"): ap.add_argument(a)
    ap.add_argument("--umb", default="auto"); ap.add_argument("--um", type=float, default=9.362)
    ap.add_argument("--max-charts", type=int, default=0, help="if > 0, keep this many crossings, evenly spaced")
    a = ap.parse_args()
    z = int(round(float(a.z))); th = np.radians(float(a.theta)); d = np.array([np.cos(th), np.sin(th)])
    if a.umb == "auto":
        axis, axsrc = auto_axis(a.scroll, a.vid, z)
    else:
        U = load_umb(a.umb)
        axis = np.array([np.interp(z, U[:, 2], U[:, 0]), np.interp(z, U[:, 2], U[:, 1])]); axsrc = f"file {os.path.basename(a.umb)}"
    st = Store(m7_key(a.scroll, a.vid), 0, mem_chunks=300)
    r_edge = edge_radius(st, axis, z, d)
    r0 = float(a.r0); r1 = r_edge / 2 if a.r1 == "auto" else float(a.r1)
    cr = crossings(st, axis, z, d, r0, r1)
    rs = np.array([c["r"] for c in cr])
    for i, c in enumerate(cr):   # sheet separation estimate: gaps to the neighbouring crossings
        gaps = [abs(rs[i] - rs[j]) for j in (i - 1, i + 1) if 0 <= j < len(rs)]
        c["sep_prev_next"] = gaps; c["sep_min"] = float(min(gaps)) if gaps else float("nan")
    sel = list(range(len(cr)))
    if a.max_charts and len(sel) > a.max_charts:
        sel = sorted(set(np.linspace(0, len(cr) - 1, a.max_charts).round().astype(int).tolist()))
    p = dict(P); p["HALF"] = int(round(5000.0 / a.um / P["STEP"]))
    os.makedirs(a.outdir, exist_ok=True)
    run = dict(scroll=a.scroll, volume_id=a.vid, z=z, theta_deg=float(a.theta), axis_xy=axis.tolist(), axis_source=axsrc,
               r_edge=r_edge, r0=r0, r1=r1, n_crossings=len(cr), selected=sel, params=p, um=a.um, builder="v1 chart.py",
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    cols = ["chart_id", "crossing_idx", "radius_vox", "ridge_width_vox", "sep_min_vox", "sep_median_line_vox",
            "valid_share", "share_lost", "share_merged", "share_unreached", "n_resid_gt3", "resid_gt3_share",
            "shear_ok_share", "stretch_ok_share", "stretch_median", "coherence", "gate_v1", "gate_v1_relaxed1pct",
            "cpu_s", "tifxyz_dir"]
    sep_med = float(np.median(np.diff(rs))) if len(rs) > 1 else float("nan")
    rows = []
    for i in sel:
        c = cr[i]
        cid = hashlib.sha1(f"{a.scroll}|{z}|{float(a.theta):.3f}|{i}".encode()).hexdigest()[:12]
        ch = build_chart(st, c["xyz"], np.r_[d, 0], p=p)
        nv = max(int(ch["valid"].sum()), 1)
        relaxed = bool(ch["gate_valid"] and ch["n_resid_gt3"] <= 0.01 * nv and ch["gate_shear"] and ch["gate_stretch"])
        od = os.path.join(a.outdir, cid)
        if ch["valid"].any():
            write_tifxyz(od, ch["xyz"].astype(float), ch["valid"], float(p["STEP"]), f"blind_{cid}",
                         extra=dict(source="blind radial-core chart, v1 builder on public m7", scroll=a.scroll,
                                    volume_id=a.vid, voxel_um=a.um))
        r = dict(chart_id=cid, crossing_idx=i, radius_vox=round(c["r"], 2), ridge_width_vox=c["width"],
                 sep_min_vox=round(c["sep_min"], 2), sep_median_line_vox=round(sep_med, 2),
                 valid_share=round(ch["valid_share"], 4), share_lost=round(ch["share_lost"], 4),
                 share_merged=round(ch["share_merged"], 4), share_unreached=round(ch["share_unreached"], 4),
                 n_resid_gt3=ch["n_resid_gt3"], resid_gt3_share=round(ch["n_resid_gt3"] / nv, 5),
                 shear_ok_share=round(ch["shear_ok_share"], 4), stretch_ok_share=round(ch["stretch_ok_share"], 4),
                 stretch_median=round(ch["stretch_median"], 4), coherence=round(ch["coherence"], 4),
                 gate_v1="PASS" if ch["gate_pass"] else "FAIL", gate_v1_relaxed1pct="PASS" if relaxed else "FAIL",
                 cpu_s=round(ch["cpu_s"], 2), tifxyz_dir=cid if ch["valid"].any() else "")
        rows.append(r); print("\t".join(str(r[k]) for k in cols), flush=True)
    with open(os.path.join(a.outdir, "manifest.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows: f.write("\t".join(str(r[k]) for k in cols) + "\n")
    run["crossings"] = cr; run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["m7_bytes_fetched"] = st.bytes_get
    json.dump(run, open(os.path.join(a.outdir, "run.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
