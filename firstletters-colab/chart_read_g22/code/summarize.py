"""summarize.py SCROLL... : tables per line and per scroll -> out/summary.json, out/<scroll>/table.tsv"""
import glob, json, sys
import numpy as np

OUT = "<work>/core/out"


def slide_mm(npz, pitch, um, step):
    f = np.load(npz); dd = f["dist_award"]; v = f["valid"]
    H = (dd.shape[0] - 1) // 2
    ii, jj = np.mgrid[-H:H + 1, -H:H + 1]
    r = np.hypot(ii, jj) * step * um / 1000
    sc = v & np.isfinite(dd)
    for b in np.arange(0, 7.5, 0.5):
        m = sc & (r >= b) & (r < b + 0.5)
        if m.sum() < 20: continue
        if (np.abs(dd[m]) <= pitch / 2).mean() < 0.5:
            return float(b)
    return None  # never slides within the scored part


def main():
    allsum = {}
    for scroll in sys.argv[1:]:
        rows_all = []; lines = []
        for fj in sorted(glob.glob(f"{OUT}/{scroll}/line[0-9]/charts.json")):
            J = json.load(open(fj)); info, rows = J["info"], J["charts"]
            od = fj.rsplit("/", 1)[0]
            pitch = info["spacing_median"]; um = info["um"]; step = info["params"]["STEP"]
            win = [r for r in rows if r["rel"] == 0][0]
            onsheet = [r for r in rows if r["d_cross"] is not None and abs(r["d_cross"]) <= 2]
            for r in onsheet:
                r["slide_mm"] = slide_mm(f"{od}/charts/c{r['k']:03d}.npz", pitch, um, step)
            neigh = {r["rel"]: (round(r["d_med_signed"], 1) if r["d_med_signed"] is not None else None)
                     for r in rows if abs(r["rel"]) <= 4}
            L = dict(line=info["line"], node=info["mesh_node"], z=info["z"], R_mesh=round(info["R_mesh"]),
                     n_cross=info["n_cross"], spacing_med=info["spacing_median"], spacing_p10_p90=info["spacing_p10_p90"],
                     width_med=info["width_median"], ray_offset_win=round(info["along_ray_offset"], 2),
                     d_cross_win=round(win["d_cross"], 2), n_charts=len(rows),
                     win_chart={k: win[k] for k in ("valid_share", "d_med_abs", "within2", "within4", "w2_0_2mm", "w2_2_4mm",
                                                    "w2_4_6mm", "w2_6_8mm", "gate_pass", "gate_valid", "gate_jump",
                                                    "gate_shear", "gate_stretch", "n_resid_gt3", "pass_halfsize_mm",
                                                    "share_merged", "share_lost")},
                     onsheet=[dict(rel=r["rel"], d_cross=round(r["d_cross"], 2), valid=round(r["valid_share"], 3),
                                   d_med=r["d_med_abs"] and round(r["d_med_abs"], 2), within2=r["within2"] and round(r["within2"], 3),
                                   slide_mm=r["slide_mm"], gate=r["gate_pass"]) for r in onsheet],
                     neighbours_dmed_signed=neigh,
                     gate_pass_share=float(np.mean([r["gate_pass"] for r in rows])),
                     valid60_share=float(np.mean([r["gate_valid"] for r in rows])),
                     jump_ok_share=float(np.mean([r["gate_jump"] for r in rows])),
                     shear_ok_share=float(np.mean([r["gate_shear"] for r in rows])),
                     stretch_ok_share=float(np.mean([r["gate_stretch"] for r in rows])),
                     passside_mm_median=float(np.median([r["pass_halfsize_mm"] for r in rows])),
                     cpu_s_median=float(np.median([r["cpu_s"] for r in rows])),
                     merged_cell_share_median=float(np.median([r["share_merged"] for r in rows])),
                     lost_cell_share_median=float(np.median([r["share_lost"] for r in rows])),
                     bytes_get_MB=info.get("bytes_get", 0) / 1e6)
            lines.append(L); rows_all += [dict(r, line=info["line"]) for r in rows]
        if not lines: continue
        best = [r for r in rows_all if r["d_med_abs"] is not None and r["d_med_abs"] <= 2 and r["valid_share"] >= 0.6]
        S = dict(lines=lines, n_charts=len(rows_all),
                 gate_pass_share=float(np.mean([r["gate_pass"] for r in rows_all])),
                 rule_part1_chart_on_sheet=len(best) > 0, n_charts_on_sheet_med2_valid60=len(best),
                 rule_part2_half_pass=float(np.mean([r["gate_pass"] for r in rows_all])) >= 0.5,
                 cpu_s_median=float(np.median([r["cpu_s"] for r in rows_all])),
                 cpu_s_p90=float(np.percentile([r["cpu_s"] for r in rows_all], 90)))
        allsum[scroll] = S
        keys = [k for k in rows_all[0].keys()]
        with open(f"{OUT}/{scroll}/table.tsv", "w") as fo:
            fo.write("\t".join(keys) + "\n")
            for r in rows_all:
                fo.write("\t".join(str(round(r.get(k), 3) if isinstance(r.get(k), float) else r.get(k)) for k in keys) + "\n")
    json.dump(allsum, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps(allsum, indent=1))


if __name__ == "__main__":
    main()
