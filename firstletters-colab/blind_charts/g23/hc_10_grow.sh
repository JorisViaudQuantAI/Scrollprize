# slot: cpu
# after: hb_190_setup
# timeout: 5400
# g23 (AWARDED scroll PHerc0211, public): GrowPatch from three chart centres of the radial-core test: two on the sheet about 44 voxels from the award
# (charts c09 and c01 of the g22 reading set) and one on the awarded sheet (chart c07, control). Builds 659e2fa and ad0f864, 90 generations.
# Seeds are snapped to m7 within 4 voxels; if no peak is found the raw centre is used and that is logged.
SCR=PHerc0211; VID=20250821151803; UMV=9.362; ZR="6200 10000"
source $INPUTS/g19lib.sh; set +e
mkdir -p /tmp/snap && cd /tmp/snap && cp $INPUTS/fl_helpers.py .; export PYTHONPATH=/tmp/snap:/content/cache/hbink/pylib
python3 -c 'import requests, tifffile, imagecodecs, zarr, fsspec' 2>/dev/null || pip -q install requests tifffile imagecodecs fsspec 'zarr==2.18.3' 'numcodecs==0.15.1'
P=PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2
SEEDS=""
for sd in s2a:3254:3518:8077 s2b:3598:3432:8088 on:3213:3466:8072; do IFS=: read n x y z <<< "$sd"
  s=$(python3 -c "import fl_helpers as H; r=H.snap_seed('$P.zarr', ($x,$y,$z), 4); print(*[int(v) for v in r[:3]]) if r else print('NONE')" 2>>$OUT/snap_err.txt | tail -1)
  echo "$n seed $x $y $z (snap half 4) -> $s" | tee -a $OUT/seeds.txt
  case "$s" in NONE|"") s="$x $y $z"; echo "$n: no m7 peak within 4 vox, raw centre used" | tee -a $OUT/seeds.txt;; esac
  set -- $s; SEEDS="$SEEDS $n:$1:$2:$3"; done
g19_scroll
