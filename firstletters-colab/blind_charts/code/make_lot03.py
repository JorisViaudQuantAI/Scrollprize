"""make_lot03.py : freeze the chart selection of lot03 (owner-blind reading lot, awarded PHerc0211 only).
Rule (written 29 Nov 2026 before any render; PRIVATE scorer output is read here, so this script is the custodian's):
 P  = every blind chart whose median distance to the award mesh is <= 4 voxels and whose share within 4 voxels is >= 0.70
      (gate ignored), at most 8, ordered by chart id;
 U  = 9 charts drawn (seed 20261130) among relaxed-gate PASS charts that are not within 30 voxels (median) of the award
      mesh or do not overlap it, at most 3 per line;
 X  = 3 cross-cut squares (1 cm2, plane spanned by the radial and the axial direction, so that it cuts through the
      sheets instead of following one), on the first three lines that supplied a U chart, centred at the median crossing radius.
Output: PHerc0211_lot03.tgz (folders PHerc0211/c01..cNN in seeded random order), KEY_lot03_PRIVATE.json, sha256."""
import csv, glob, json, os, random, shutil, hashlib, tarfile, numpy as np, tifffile
B = "/home/user/vesuvius/core/out/blind211_full"; O = "/home/user/vesuvius/core/out/lot03"
rng = random.Random(20261130)
rows = []
for man in sorted(glob.glob(B + "/z*/manifest_scored_PRIVATE.tsv")):
    line = os.path.basename(os.path.dirname(man))
    for r in csv.DictReader(open(man), delimiter="\t"):
        r["line"] = line; r["dir"] = os.path.join(os.path.dirname(man), r["tifxyz_dir"]); rows.append(r)
f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
P = sorted([r for r in rows if f(r, "d_med_abs_vox") <= 4 and f(r, "within4_share") >= 0.70], key=lambda r: r["chart_id"])[:8]
pool = sorted([r for r in rows if r["gate_v1_relaxed1pct"] == "PASS" and not (f(r, "d_med_abs_vox") <= 30)], key=lambda r: r["chart_id"])
rng.shuffle(pool); U = []; per = {}
for r in pool:
    if len(U) == 9: break
    if per.get(r["line"], 0) < 3: U.append(r); per[r["line"]] = per.get(r["line"], 0) + 1
xl = []
for r in U:
    if r["line"] not in xl: xl.append(r["line"])
items = [dict(tier="P", **{k: r[k] for k in ("chart_id", "line", "dir", "radius_vox", "gate_v1_relaxed1pct", "d_med_abs_vox", "within4_share")}) for r in P]
items += [dict(tier="U", **{k: r[k] for k in ("chart_id", "line", "dir", "radius_vox", "gate_v1_relaxed1pct", "d_med_abs_vox", "within4_share")}) for r in U]
tmp = O + "/build/PHerc0211"; shutil.rmtree(O + "/build", ignore_errors=True); os.makedirs(tmp)
for line in xl[:3]:
    run = json.load(open(f"{B}/{line}/run.json")); ax = np.array(run["axis_xy"]); z0 = run["z"]; th = np.radians(run["theta_deg"])
    rr = float(np.median([f(r, "radius_vox") for r in rows if r["line"] == line]))
    er = np.array([np.cos(th), np.sin(th)]); s = (np.arange(179) - 89) * 6.0
    uu, vv = np.meshgrid(s, s)          # u along radius, v along axis
    d = f"{O}/xcut_{line}"; os.makedirs(d, exist_ok=True)
    for nm, a in (("x", ax[0] + (rr + uu) * er[0]), ("y", ax[1] + (rr + uu) * er[1]), ("z", z0 + vv)):
        tifffile.imwrite(f"{d}/{nm}.tif", a.astype(np.float32))
    json.dump(dict(uuid="xcut_" + line, name="xcut_" + line, type="seg", format="tifxyz", scale=[1/6, 1/6], scroll="PHerc0211",
                   volume_id="20250821151803", voxel_um=9.362, source="cross-cut plane (radial x axial), not a sheet surface"), open(d + "/meta.json", "w"))
    items.append(dict(tier="X", chart_id="xcut_" + line, line=line, dir=d, radius_vox=round(rr, 1)))
rng.shuffle(items)
for i, it in enumerate(items, 1):
    it["lot_chart"] = f"c{i:02d}"; shutil.copytree(it["dir"], f"{tmp}/c{i:02d}")
tgz = O + "/PHerc0211_lot03.tgz"
with tarfile.open(tgz, "w:gz") as t: t.add(tmp, arcname="PHerc0211")
key = dict(rule=__doc__, seed=20261130, n=len(items), counts={k: sum(i["tier"] == k for i in items) for k in "PUX"}, items=items,
           archive_sha256=hashlib.sha256(open(tgz, "rb").read()).hexdigest())
json.dump(key, open(O + "/KEY_lot03_PRIVATE.json", "w"), indent=1)
print(key["counts"], "n", key["n"], "archive", os.path.getsize(tgz), key["archive_sha256"])
print("key sha256", hashlib.sha256(open(O + "/KEY_lot03_PRIVATE.json", "rb").read()).hexdigest())
print("P lines", [i["line"] for i in items if i["tier"] == "P"], "U lines", [i["line"] for i in items if i["tier"] == "U"])
