# slot: cpu
# after: hb_170_setup
# timeout: 3000
# g23 lot03 (awarded PHerc0211 only): render the frozen lot03 charts as bc01, bc02, ... 41 layers, mesh at layer 20.
export WLSC=PHerc0211; source $INPUTS/hb_env.sh; source $INPUTS/hb_read.sh; source $INPUTS/g17lib.sh; g17_need 900
python -c 'import imagecodecs' 2>/dev/null || python -m pip -q install imagecodecs
G=/content/cache/lot03; mkdir -p $G; tar xzf $INPUTS/PHerc0211_lot03.tgz -C $G; ls $G/PHerc0211 | tee $OUT/ls.txt
for d in $G/PHerc0211/c*; do n=b$(basename $d); RXARGS="" RWORKERS=4 RTHREADS=2 si_render $n $VOL $d; [ -s $C/renders/$n/render_meta.json ] && echo "render $n ok" | tee -a $OUT/status.txt || echo "render $n FAILED" | tee -a $OUT/status.txt; done
