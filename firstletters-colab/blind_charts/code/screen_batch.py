"""screen_batch.py NAME [THR] : contact sheets for a batch read in desc order only (PRIVATE). Writes out/batches/NAME/screen/."""
import glob, json, os, re, subprocess, sys
name = sys.argv[1]; thr = sys.argv[2] if len(sys.argv) > 2 else "0.08"
B = f"/home/user/vesuvius/core/out/batches/{name}"; it = []
for d in sorted(glob.glob(f"{B}/read/*/full/*__stdesc__studio_z+0.png")):
    n = re.search(r"full/(.+?)__stdesc", d).group(1); c = d.replace("stdesc__studio_z+0", "20")
    if os.path.exists(c): it.append(dict(id=n, asc=None, desc=d, ct=c))
CAL = next((d for d in (B + "/read/ja/cal", B + "/read/jb/cal", "/home/user/vesuvius/core/out/batches/g27/read/ja/cal") if os.path.isdir(d)), None)
os.makedirs(B + "/screen", exist_ok=True); json.dump(it, open(B + "/screen/items.json", "w"))
print(len(it), "charts"); subprocess.run(["python3", "/home/user/vesuvius/core/code/tile_screen.py", B + "/screen/items.json", B + "/screen/sheets", "--thr", thr, "--seed", str(abs(hash(name)) % 1000), "--prefix", name.upper() + "_"] + (["--cal-dir", CAL] if CAL and "--s48" not in sys.argv else []))
