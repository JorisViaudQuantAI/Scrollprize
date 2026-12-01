"""summarize2.py : v2 tables. Test lines = line n1..n3; tuning lines = line1..5 (PHerc0211)."""
import glob, json
import numpy as np
from summarize import slide_mm

OUT = "<work>/core/out/v2"


def load(od):
    info = json.load(open(f"{od}/crossings.json"))["info"]
    rows = {}
    for l in open(f"{od}/rows.jsonl"):
        r = json.loads(l); rows[r["k"]] = r
    return info, sorted(rows.values(), key=lambda r: r["k"])


res = {}
for scroll in ("PHerc0211", "PHerc0846B", "PHerc0343"):
    for kind, pat in (("test", "line n[0-9]"), ("tune", "line[0-9]")):
        L = []; allr = []
        for od in sorted(glob.glob(f"{OUT}/{scroll}/{pat.replace(' ', '')}")):
            info, rows = load(od)
            if not rows: continue
            pitch = info["spacing_median"]
            win = [r for r in rows if r["rel"] == 0]
            on = [r for r in rows if r["d_med_abs"] is not None and r["d_med_abs"] <= 2 and r["valid_share"] >= 0.6]
            for r in on:
                r["slide_mm"] = slide_mm(f"{od}/charts/c{r['k']:03d}.npz", pitch, info["um"], info["params"]["STEP"])
            seeded = [r for r in rows if r["d_cross"] is not None and abs(r["d_cross"]) <= 2]
            for r in seeded:
                if "slide_mm" not in r:
                    r["slide_mm"] = slide_mm(f"{od}/charts/c{r['k']:03d}.npz", pitch, info["um"], info["params"]["STEP"])
            ds = [(r["rel"], r["d_med_signed"]) for r in rows if r["d_med_signed"] is not None]
            pairs = [(a, b) for (ra, a), (rb, b) in zip(ds[:-1], ds[1:]) if rb == ra + 1]
            collapsed = float(np.mean([abs(a - b) < 0.5 * pitch for a, b in pairs])) if pairs else None
            g = lambda k: float(np.mean([bool(r[k]) for r in rows]))
            L.append(dict(line=info["line"], node=info["mesh_node"], z=info["z"], n_cross=info["n_cross"], pitch=pitch,
                          ray_offset=round(info["along_ray_offset"], 2), n_charts=len(rows), collapsed_pairs=collapsed,
                          win=({k: (round(v, 3) if isinstance(v, float) else v) for k, v in win[0].items()
                                if k in ("d_cross", "valid_share", "bridged_share", "outlier_share_before", "d_med_abs", "within2",
                                         "w2_0_2mm", "w2_2_4mm", "w2_4_6mm", "w2_6_8mm", "gate_pass", "shear_le8_flat")} if win else None),
                          on_sheet=[dict(rel=r["rel"], d_med=round(r["d_med_abs"], 2), within2=round(r["within2"], 3),
                                         valid=round(r["valid_share"], 3), gate=r["gate_pass"], slide_mm=r["slide_mm"]) for r in on],
                          seeded_on_sheet=[dict(rel=r["rel"], d_cross=round(r["d_cross"], 2), d_med=r["d_med_abs"] and round(r["d_med_abs"], 2),
                                                slide_mm=r["slide_mm"]) for r in seeded],
                          gate_pass_share=g("gate_pass"), valid60=g("gate_valid"), bridged_ok=g("gate_bridged"), shear_ok=g("gate_shear"),
                          bridged_med=float(np.median([r["bridged_share"] for r in rows])),
                          outlier_med=float(np.median([r["outlier_share_before"] for r in rows])),
                          outlier_max=float(np.max([r["outlier_share_before"] for r in rows])),
                          cpu_med=float(np.median([r["cpu_s"] for r in rows])),
                          neigh={r["rel"]: round(r["d_med_signed"], 1) for r in rows if abs(r["rel"]) <= 3 and r["d_med_signed"] is not None}))
            allr += rows
        if not allr: continue
        part1 = any(r["d_med_abs"] is not None and r["d_med_abs"] <= 2 and r["valid_share"] >= 0.6 for r in allr)
        share = float(np.mean([r["gate_pass"] for r in allr]))
        res.setdefault(scroll, {})[kind] = dict(lines=L, n_charts=len(allr), gate_pass_share=share, part1=part1,
                                                part2=share >= 0.5, cpu_med=float(np.median([r["cpu_s"] for r in allr])))
json.dump(res, open(f"{OUT}/summary_v2.json", "w"), indent=1)
for sc, d in res.items():
    for kind, S in d.items():
        print("==", sc, kind, {k: S[k] for k in S if k != "lines"})
        for l in S["lines"]:
            print("  ", json.dumps(l))
