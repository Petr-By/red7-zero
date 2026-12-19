# job 115 (exp 066): resume the exp 051 control run C for 18 h in its own folder, then last checkpoint vs C/400, 4,000 games.
E=experiments/066-longer-training; S=experiments/051-score-head/C; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
C400=$S/ckpt_iter400.pt
test -f $C400 && test -f $S/state.pt && test -f $S/buffer.pkl || exit 3
echo "STAGE copy"; t=$SECONDS
if [ ! -f $E/C/state.pt ]; then
  mkdir -p $E/C && cp $S/buffer.pkl $S/config.json $S/metrics.jsonl $S/training_log.csv $S/ckpt_iter450.pt $E/C/ && cp $S/state.pt $E/C/state.pt || exit 5
fi
echo "TIMING copy $((SECONDS - t)) s"
echo "STAGE train"; t=$SECONDS
COMMON="--engine full --init $O --iters 100000 --games-per-iter 200 --sims 800 --K 2 --value-mode mix --value-lambda 0.25 --lr 3e-4 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random --eval-games 20 --save-every 10 --max-seconds 64800 --seed 11"
if [ ! -f $E/C/TRAINED ]; then
  caffeinate -i python scripts/train.py $COMMON --out $E/C > $E/train_C.log 2>&1 || { tail -n 20 $E/train_C.log; exit 6; }
  touch $E/C/TRAINED
fi
echo "TIMING train $((SECONDS - t)) s"
echo "STAGE checkpoint"
L=$(ls $E/C/ckpt_iter*.pt | python -c "import re,sys; p=sys.stdin.read().split(); print(max(p, key=lambda x: int(re.search(r'iter(\d+)\.pt$', x).group(1))))") || exit 7
echo "L=$L" | tee $E/ckpts.txt
echo "STAGE h2h"; t=$SECONDS
caffeinate -i python scripts/h2h.py --a azgz-search:$L:1600:4:3 --b azgz-search:$C400:1600:4:3 --games 4000 --chunk 50 --procs 9 --seed 6 --out $E/L_vs_C400_4000.json || exit 8
echo "TIMING h2h $((SECONDS - t)) s"
