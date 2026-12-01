# slot: gpu
# after: hf_10_rlot, hb_172_ip343
# timeout: 3300
# g23 lot03 (awarded PHerc0211 only): Studio s48 Hann both orders + post on every rendered lot03 chart. Each chart self-skips if less than 240 s remain.
export WLSC=PHerc0211; source $INPUTS/hb_env.sh; source $INPUTS/hb_read.sh; source $INPUTS/g17lib.sh
for d in /content/cache/lot03/PHerc0211/c*; do n=b$(basename $d)
  [ -s $C/renders/$n/render_meta.json ] || { echo "SKIP $n: no render" | tee -a $OUT/skip.txt; continue; }
  [ $(g17_left) -lt 240 ] && { echo "SKIP $n: $(g17_left) s left" | tee -a $OUT/skip.txt; continue; }
  t=$(date +%s); g17_ink $n; echo "ink $n $(( $(date +%s)-t )) s" | tee -a $OUT/status.txt; done
