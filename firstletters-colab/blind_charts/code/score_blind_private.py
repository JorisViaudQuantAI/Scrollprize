"""score_blind_private.py MANIFEST_TSV AWARD_MESH_DIR [--out scored.tsv]
PRIVATE scorer, run only after a blind run (run_blind.py). Reads the manifest and each chart's tifxyz (next to the
manifest), and adds: median |point-to-plane distance| to the award mesh over the chart cells whose foot lies on the
mesh, the share of those cells within 4 voxels, and the scored share of the chart. Kept separate from the producer."""
import argparse, os
import numpy as np, tifffile
from core_lib import MeshScorer


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("mesh"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.manifest))
    lines = open(a.manifest).read().splitlines()
    hdr = lines[0].split("\t"); rows = [dict(zip(hdr, l.split("\t"))) for l in lines[1:]]
    ms = MeshScorer(a.mesh)
    add = ["scored_share", "d_med_abs_vox", "d_med_signed_vox", "within4_share", "on_award_sheet"]
    for r in rows:
        r.update({k: "" for k in add})
        if not r["tifxyz_dir"]: continue
        d = os.path.join(base, r["tifxyz_dir"])
        P = np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "xyz"], -1).astype(float)
        v = P[..., 2] > 0
        dd = ms.dist(P[v]); sc = np.isfinite(dd)
        r["scored_share"] = f"{sc.mean():.3f}"
        if sc.sum() >= 20:
            r["d_med_abs_vox"] = f"{np.median(np.abs(dd[sc])):.2f}"; r["d_med_signed_vox"] = f"{np.median(dd[sc]):.2f}"
            r["within4_share"] = f"{(np.abs(dd[sc]) <= 4).mean():.3f}"
            r["on_award_sheet"] = "yes" if np.median(np.abs(dd[sc])) <= 4 else "no"
        else:
            r["on_award_sheet"] = "no (off mesh)"
    out = a.out or os.path.join(base, "manifest_scored_PRIVATE.tsv")
    with open(out, "w") as f:
        f.write("\t".join(hdr + add) + "\n")
        for r in rows: f.write("\t".join(r[k] for k in hdr + add) + "\n")
    n = len(rows); npass = sum(r["gate_v1"] == "PASS" for r in rows)
    on = [r for r in rows if r["on_award_sheet"] == "yes"]
    print(f"{out}: charts {n}, gate PASS {npass}, on award sheet (median <= 4 vox) {len(on)}, "
          f"of which PASS {sum(r['gate_v1'] == 'PASS' for r in on)}, relaxed-PASS {sum(r['gate_v1_relaxed1pct'] == 'PASS' for r in on)}")
    for r in on:
        print("  ", r["chart_id"], r["radius_vox"], r["d_med_abs_vox"], r["within4_share"], r["gate_v1"], r["gate_v1_relaxed1pct"])


if __name__ == "__main__":
    main()
