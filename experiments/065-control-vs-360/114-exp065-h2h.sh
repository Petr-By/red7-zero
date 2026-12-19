# job 114 (exp 065): control C/400 (exp 051) vs 360, same play search, 4,000 games. ~4.6 h.
E=experiments/065-control-vs-360; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
A=experiments/051-score-head/C/ckpt_iter400.pt
test -f $A || exit 3
echo "STAGE smoke"; t=$SECONDS
python scripts/h2h.py --a azgz-search:$A:200:2:3 --b azgz-search:$O:200:2:3 --games 18 --chunk 18 --procs 9 --seed 99 --out $E/smoke.json || exit 4
echo "TIMING smoke $((SECONDS - t)) s"
echo "STAGE h2h"; t=$SECONDS
caffeinate -i python scripts/h2h.py --a azgz-search:$A:1600:4:3 --b azgz-search:$O:1600:4:3 --games 4000 --chunk 50 --procs 9 --seed 5 --out $E/h2h_4000_seed5.json || exit 5
echo "TIMING h2h $((SECONDS - t)) s"
