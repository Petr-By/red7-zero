# job 116 (exp 067): plateau causes, arms N (training noise) and T (teacher strength). 6 h + 6 h training, then two 4,000-game matches. ~26-28 h.
E=experiments/067-plateau-causes; S=experiments/066-longer-training/C; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
B0=$S/ckpt_iter1780.pt
test -f $B0 && test -f $S/state.pt && test -f $S/buffer.pkl || exit 3
BASE="--engine full --init $O --iters 100000 --games-per-iter 200 --value-mode mix --value-lambda 0.25 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random --eval-games 20 --save-every 10 --max-seconds 21600 --seed 11"
arm() {  # name, extra flags
  echo "STAGE train_$1"; t=$SECONDS
  if [ ! -f $E/$1/state.pt ]; then
    mkdir -p $E/$1 && cp $S/buffer.pkl $S/config.json $S/metrics.jsonl $S/training_log.csv $E/$1/ && cp $S/state.pt $E/$1/state.pt || return 1
  fi
  if [ ! -f $E/$1/TRAINED ]; then
    caffeinate -i python scripts/train.py $BASE $2 --out $E/$1 > $E/train_$1.log 2>&1 || { tail -n 20 $E/train_$1.log; return 1; }
    touch $E/$1/TRAINED
  fi
  echo "TIMING train_$1 $((SECONDS - t)) s"
}
last() { ls $1/ckpt_iter*.pt | python -c "import re,sys; p=sys.stdin.read().split(); print(max(p, key=lambda x: int(re.search(r'iter(\d+)\.pt$', x).group(1))))"; }
match() {  # name, seed
  echo "STAGE h2h_$1"; t=$SECONDS
  L=$(last $E/$1) || return 1
  echo "$1=$L" | tee -a $E/ckpts.txt
  caffeinate -i python scripts/h2h.py --a azgz-search:$L:1600:4:3 --b azgz-search:$B0:1600:4:3 --games 4000 --chunk 50 --procs 9 --seed $2 --out $E/${1}_vs_B0_4000.json || return 1
  echo "TIMING h2h_$1 $((SECONDS - t)) s"
}
arm N "--sims 800 --K 2 --lr 1e-4 --lr-final 1e-4 --grad-steps 600" || exit 4
arm T "--sims 1600 --K 4 --lr 3e-4" || exit 5
match N 7 || exit 6
match T 8 || exit 7
