"""posthoc.py : diagnostic gate variants recomputed from the saved charts (NOT the pre-registered gate).
V0 = gate as written (check); V1 = jump rule relaxed to <= 1 % of valid cells with residual > 3 voxels;
V2 = V1 on the central 6 x 6 mm sub-square (valid share counted on that square);
V3 = V1 without the stretch condition (orthographic-flatness requirement dropped)."""
import glob, json
import numpy as np
from chart import gate

OUT = "<work>/core/out"
res = {}
for scroll in ("PHerc0211", "PHerc0846B", "PHerc0343"):
    cnt = dict(n=0, V0=0, V1=0, V2=0, V3=0)
    for cj in sorted(glob.glob(f"{OUT}/{scroll}/line[0-9]/charts.json")):
        J = json.load(open(cj)); p = J["info"]["params"]; um = J["info"]["um"]
        od = cj.rsplit("/", 1)[0]
        for r in J["charts"]:
            f = np.load(f"{od}/charts/c{r['k']:03d}.npz")
            v = f["valid"]; h = np.where(v, (f["xyz"] - f["seed"]) @ f["n"], np.nan)
            c = dict(valid=v, h=h, state=f["state"], params=p)
            g = gate(c)
            nv = max(v.sum(), 1)
            j1 = g["n_resid_gt3"] <= 0.01 * nv
            v1 = g["gate_valid"] and j1 and g["gate_shear"] and g["gate_stretch"]
            H = p["HALF"]; k = int(round(3000 / um / p["STEP"]))
            sl = (slice(H - k, H + k + 1),) * 2
            c2 = dict(valid=v[sl], h=h[sl], state=f["state"][sl], params=p); g2 = gate(c2)
            v2 = g2["gate_valid"] and g2["n_resid_gt3"] <= 0.01 * max(v[sl].sum(), 1) and g2["gate_shear"] and g2["gate_stretch"]
            v3 = g["gate_valid"] and j1 and g["gate_shear"]
            cnt["n"] += 1; cnt["V0"] += g["gate_pass"]; cnt["V1"] += v1; cnt["V2"] += v2; cnt["V3"] += v3
    res[scroll] = {k: (v if k == "n" else round(v / max(cnt["n"], 1), 3)) for k, v in cnt.items()}
json.dump(res, open(f"{OUT}/posthoc_gate_variants.json", "w"), indent=1)
print(json.dumps(res, indent=1))
