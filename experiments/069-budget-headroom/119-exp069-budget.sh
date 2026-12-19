# job 119 (exp 069): C/400 with 4x search budget vs the normal budget, two splits, 2,000 games each. ~12 h.
E=experiments/069-budget-headroom; C=experiments/051-score-head/C/ckpt_iter400.pt
test -f $C || exit 2
B=azgz-search:$C:1600:4:3
m() { echo "STAGE h2h_$1"; t=$SECONDS
  caffeinate -i python scripts/h2h.py --a $2 --b $B --games 2000 --chunk 50 --procs 9 --seed $3 --out $E/${1}_vs_normal_2000.json || return 1
  echo "TIMING h2h_$1 $((SECONDS - t)) s"; }
m D8 azgz-search:$C:6400:8:3 13 || exit 3
m D4 azgz-search:$C:6400:4:3 14 || exit 4
