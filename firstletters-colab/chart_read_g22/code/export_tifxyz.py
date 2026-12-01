"""export_tifxyz.py : write the award-crossing chart of every line as a tifxyz folder (x/y/z.tif, mask.tif, meta.json)."""
import glob, json, os
import numpy as np, tifffile
for cj in sorted(glob.glob("<work>/core/out/*/line[0-9]/charts.json")):
    J = json.load(open(cj)); info = J["info"]; od = cj.rsplit("/", 1)[0]
    k = info["i_win"]; f = np.load(f"{od}/charts/c{k:03d}.npz")
    d = f"{od}/tifxyz_c{k:03d}"; os.makedirs(d, exist_ok=True)
    for i, c in enumerate("xyz"):
        a = np.where(f["valid"], f["xyz"][..., i], 0).astype(np.float32); tifffile.imwrite(f"{d}/{c}.tif", a)
    tifffile.imwrite(f"{d}/mask.tif", f["valid"].astype(np.uint8) * 255)
    S = info["params"]["STEP"]
    json.dump(dict(format="tifxyz", type="seg", uuid=f"core_{info['scroll']}_line{info['line']}_c{k:03d}", scale=[1 / S, 1 / S],
                   scroll=info["scroll"], source="radial-core local chart on public m7 surface prediction (level 0)",
                   seed=f["seed"].tolist(), normal=f["n"].tolist(), t1=f["t1"].tolist(), t2=f["t2"].tolist(), params=info["params"]),
              open(f"{d}/meta.json", "w"), indent=1)
    print(d)
