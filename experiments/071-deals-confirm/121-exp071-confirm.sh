# job 121 (exp 071): C/400 at 12,800 simulations over 32 deals vs 6,400 over 8 deals, 1,000 games. ~7 h.
E=experiments/071-deals-confirm; C=experiments/051-score-head/C/ckpt_iter400.pt
test -f $C || exit 2
echo "STAGE h2h"; t=$SECONDS
caffeinate -i python scripts/h2h.py --a azgz-search:$C:12800:32:3 --b azgz-search:$C:6400:8:3 --games 1000 --chunk 50 --procs 9 --seed 15 --out $E/A_vs_B_1000.json || exit 3
echo "TIMING h2h $((SECONDS - t)) s"
