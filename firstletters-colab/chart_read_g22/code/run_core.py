"""run_core.py SCROLL LINE_ID ROW COL K [UMB_JSON|auto] [MESH_DIR]
Radial line from the axis through award-mesh node (ROW, COL); ridge crossings along it; a chart at every crossing
within K crossings of the award sheet's crossing; scores against the award mesh.  Writes out/<scroll>/line<id>/."""
import json, os, sys, time
import numpy as np
from chunkstore import Store, m7_key, M7
from chart import build_chart, gate, P
from core_lib import load_tifxyz, MeshScorer, load_umb, umb_at, ray_crossings

OUT = "<work>/core/out"
MESH = {"PHerc0211": "<work>/hq/win",
        "PHerc0846B": "<work>/brkzak/pherc0846b_submission/input/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750",
        "PHerc0343": "<work>/hb/pkg/pos/m343"}
UMB = {"PHerc0211": "<work>/wl/inv/umb_0211.json",
       "PHerc0343": "<work>/winners/pherc343-first-letters/inputs/umbilicus_PHerc0343.json",
       "PHerc0846B": "<work>/core/out/PHerc0846B/umb_est.json"}


def subsquare_pass(c):
    """largest centred sub-square (half-size in cells) for which the gate passes"""
    H = c["params"]["HALF"]; best = 0
    for k in range(10, H + 1, 5):
        sl = (slice(H - k, H + k + 1),) * 2
        sub = dict(valid=c["valid"][sl], h=c["h"][sl], state=c["state"][sl], params=c["params"])
        if gate(sub)["gate_pass"]: best = k
    return best


def main():
    scroll, lid, row, col, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    um = M7[scroll][1]
    p_ch = dict(P); p_ch["HALF"] = int(round(5000.0 / um / P["STEP"]))  # 10 mm square
    od = f"{OUT}/{scroll}/line{lid}"; os.makedirs(od + "/charts", exist_ok=True)
    X, v = load_tifxyz(MESH[scroll]); assert v[row, col]
    U = load_umb(UMB[scroll])
    p = X[row, col]; z = int(round(p[2])); a = umb_at(U, p[2])
    d = p[:2] - a; R = float(np.linalg.norm(d)); d /= R
    s = Store(m7_key(scroll), 0, mem_chunks=300)
    ms = MeshScorer(MESH[scroll])
    tt, prof, cr = ray_crossings(s, a, z, d, t_max=float(min(4500, 0.5 * s.shape[1])))
    tc = np.array([c["t"] for c in cr])
    # distance of each crossing centre to the award mesh (point-to-plane)
    for c in cr:
        c["d_mesh"] = float(ms.dist(np.array(c["xyz"]))[0])
    iw = int(np.argmin(np.abs(tc - R)))
    info = dict(scroll=scroll, line=lid, mesh_node=[row, col], mesh_point=p.tolist(), axis_xy=a.tolist(), z=z, dir=d.tolist(),
                R_mesh=R, n_cross=len(cr), i_win=iw, t_win=float(tc[iw]), along_ray_offset=float(tc[iw] - R),
                spacing_median=float(np.median(np.diff(tc))), spacing_p10_p90=np.percentile(np.diff(tc), [10, 90]).tolist(),
                width_median=float(np.median([c["width"] for c in cr])), params=p_ch, um=um)
    json.dump(dict(info=info, crossings=cr), open(f"{od}/crossings.json", "w"), indent=1)
    np.save(f"{od}/ray_profile.npy", np.packbits(prof))
    rows = []
    H, S = p_ch["HALF"], p_ch["STEP"]
    ii, jj = np.mgrid[-H:H + 1, -H:H + 1]
    rmm = np.hypot(ii, jj) * S * um / 1000.0
    lo, hi = max(0, iw - K), min(len(cr), iw + K + 1)
    done = {}
    if os.path.exists(f"{od}/rows.jsonl"):
        for l in open(f"{od}/rows.jsonl"):
            q = json.loads(l); done[q["k"]] = q
    for k in range(lo, hi):
        if k in done and os.path.exists(f"{od}/charts/c{k:03d}.npz"):
            rows.append(done[k]); continue
        c = build_chart(s, cr[k]["xyz"], np.r_[d, 0], p=p_ch)
        dd = np.full(c["valid"].shape, np.nan)
        dd[c["valid"]] = ms.dist(c["xyz"][c["valid"]])
        ad = np.abs(dd); sc = np.isfinite(dd)
        r = dict(k=k, rel=k - iw, t=cr[k]["t"], width=cr[k]["width"], d_cross=cr[k]["d_mesh"],
                 coherence=c["coherence"], cpu_s=c["cpu_s"], wall_s=c["wall_s"])
        for key in ("valid_share", "max_resid", "n_resid_gt3", "max_dh", "shear_ok_share", "stretch_ok_share",
                    "stretch_median", "share_lost", "share_merged", "share_unreached", "gate_valid", "gate_jump",
                    "gate_shear", "gate_stretch", "gate_pass"):
            r[key] = c[key]
        r["scored_share"] = float(sc.sum() / max(c["valid"].sum(), 1))
        r["d_med_signed"] = float(np.nanmedian(dd)) if sc.any() else None
        r["d_med_abs"] = float(np.nanmedian(ad)) if sc.any() else None
        r["within2"] = float((ad[sc] <= 2).mean()) if sc.any() else None
        r["within4"] = float((ad[sc] <= 4).mean()) if sc.any() else None
        for b0, b1 in ((0, 2), (2, 4), (4, 6), (6, 8)):
            m = sc & (rmm >= b0) & (rmm < b1)
            r[f"w2_{b0}_{b1}mm"] = float((ad[m] <= 2).mean()) if m.sum() > 20 else None
        r["pass_halfsize_mm"] = subsquare_pass(c) * S * um / 1000.0 * 2
        rows.append(r)
        np.savez_compressed(f"{od}/charts/c{k:03d}.npz", xyz=c["xyz"], valid=c["valid"], state=c["state"],
                            n=c["n"], t1=c["t1"], t2=c["t2"], seed=c["seed"], dist_award=dd.astype(np.float32))
        open(f"{od}/rows.jsonl", "a").write(json.dumps(r) + "\n")
        print(json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items()}), flush=True)
    info.update(n_get=s.n_get, bytes_get=s.bytes_get)
    json.dump(dict(info=info, charts=rows), open(f"{od}/charts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
