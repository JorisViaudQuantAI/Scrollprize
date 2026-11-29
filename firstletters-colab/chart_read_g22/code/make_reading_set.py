"""make_reading_set.py : pick on-sheet and decoy v2 charts per scroll, write neutral tifxyz dirs + private key."""
import glob, json, os, random, tarfile, shutil
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from core_lib import load_tifxyz
from run_core import MESH
from tifxyz_io import write_tifxyz

OUT = "<work>/core/out"
RS = f"{OUT}/reading_set"
UM = {"PHerc0211": 9.362, "PHerc0846B": 9.362, "PHerc0343": 8.64}
VOL = {"PHerc0211": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
       "PHerc0846B": "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr",
       "PHerc0343": "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr"}


def lettered_nodes(scroll, shape):
    """boolean (rows, cols) of award-mesh nodes in the lettered area"""
    if scroll == "PHerc0343":   # published letter boxes, render pixels = 20 x grid nodes
        L = np.zeros(shape, bool)
        for x0, y0, x1, y1 in json.load(open("<work>/hb/pkg/pos/boxes343.json")):
            L[int(y0 // 20):int(y1 // 20) + 1, int(x0 // 20):int(x1 // 20) + 1] = True
        return L, "letter boxes of the award (render px / 20)"
    if scroll == "PHerc0846B":
        a = cv2.imread("<work>/brkzak/pherc0846b_submission/output/"
                       "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3.png", 0)
        src = "award reader-v3 prediction map"
    else:
        a = cv2.imread("<work>/hq/win/ds8_reader-v3-ti.jpg", 0)
        src = "award-mesh reader-v3 prediction thumbnail"
    a = cv2.resize(a.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    s = ndi.uniform_filter(a, 5)
    return s >= np.percentile(s, 60), src + ", 5-node mean in the top 40 %"


def main():
    random.seed(20261129)
    key = {}
    os.makedirs(RS, exist_ok=True)
    for scroll in ("PHerc0211", "PHerc0846B", "PHerc0343"):
        X, v = load_tifxyz(MESH[scroll]); Lm, lsrc = lettered_nodes(scroll, v.shape)
        rr, cc = np.nonzero(v); tree = cKDTree(X[v])
        cands = []
        for cj in sorted(glob.glob(f"{OUT}/v2/{scroll}/line*/rows.jsonl")):
            od = cj.rsplit("/", 1)[0]; line = od.rsplit("line", 1)[1]
            info = json.load(open(f"{od}/crossings.json"))["info"]
            seen = {}
            for l in open(cj):
                r = json.loads(l); seen[r["k"]] = r
            for r in seen.values():
                if not r["gate_pass"] or r["d_med_abs"] is None: continue
                r = dict(r, line=line, od=od, pitch=info["spacing_median"])
                cands.append(r)
        on = [r for r in cands if r["d_med_abs"] <= 2 and r["valid_share"] >= 0.6]
        for r in on:
            f = np.load(f"{r['od']}/charts/c{r['k']:03d}.npz")
            dd, idx = tree.query(f["xyz"][f["valid"]], k=1)
            ok = dd <= 15
            r["lettered_share"] = float(Lm[rr[idx[ok]], cc[idx[ok]]].mean()) if ok.any() else 0.0
        on.sort(key=lambda r: (-(r["lettered_share"] >= 0.3), -r["within2"]))
        pick_on = []
        for r in on:   # at most one per (line) first, then fill
            if len(pick_on) < 3 and all(q["line"] != r["line"] for q in pick_on): pick_on.append(r)
        for r in on:
            if len(pick_on) < 3 and r not in pick_on: pick_on.append(r)
        lines_on = {r["line"] for r in pick_on}
        dec = [r for r in cands if 1 <= abs(r["rel"]) <= 5 and r["d_med_abs"] > 0.5 * r["pitch"]
               and r["valid_share"] >= 0.6]
        dec.sort(key=lambda r: (r["line"] not in lines_on, random.random()))
        pick_dec = []
        for r in dec:   # spread over lines and offsets
            if len(pick_dec) < 6 and sum(q["line"] == r["line"] for q in pick_dec) < 2 and \
                    all(not (q["line"] == r["line"] and q["rel"] == r["rel"]) for q in pick_dec):
                pick_dec.append(r)
        for r in dec:
            if len(pick_dec) < 6 and r not in pick_dec: pick_dec.append(r)
        allp = [("on", r) for r in pick_on] + [("decoy", r) for r in pick_dec]
        random.shuffle(allp)
        sd = f"{RS}/{scroll}"; shutil.rmtree(sd, ignore_errors=True); os.makedirs(sd)
        key[scroll] = dict(lettered_area_source=lsrc, volume=VOL[scroll], voxel_um=UM[scroll], charts={})
        for i, (kind, r) in enumerate(allp, 1):
            name = f"c{i:02d}"
            f = np.load(f"{r['od']}/charts/c{r['k']:03d}.npz")
            shp = write_tifxyz(f"{sd}/{name}", f["flat_xyz"], f["flat_valid"], 4.0, f"{scroll}_{name}")
            key[scroll]["charts"][name] = dict(kind=kind, source_line=r["line"], crossing=r["k"], rel_to_award_crossing=r["rel"],
                                               d_med_signed=round(r["d_med_signed"], 2), d_med_abs=round(r["d_med_abs"], 2),
                                               within2=round(r["within2"], 3), sheet_offset_pitches=round(r["d_med_signed"] / r["pitch"], 2),
                                               lettered_share=round(r.get("lettered_share", float("nan")), 3) if kind == "on" else None,
                                               valid_share=round(r["valid_share"], 3), bridged_share=round(r["bridged_share"], 3),
                                               grid=list(shp))
        tgz = f"{RS}/{scroll}_charts.tgz"
        with tarfile.open(tgz, "w:gz") as t:
            t.add(sd, arcname=scroll)
        key[scroll]["counts"] = dict(on=len(pick_on), decoy=len(pick_dec), tgz_MB=round(os.path.getsize(tgz) / 1e6, 2))
        print(scroll, key[scroll]["counts"], [(n, c["kind"], c["d_med_abs"], c["lettered_share"]) for n, c in key[scroll]["charts"].items()])
    json.dump(key, open(f"{RS}/KEY_private.json", "w"), indent=1)


if __name__ == "__main__":
    main()
