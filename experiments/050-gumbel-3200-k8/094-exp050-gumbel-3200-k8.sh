# job 094 (exp 050): continue the Gumbel net from exp 049 iteration 830 with 3,200 sims over K=8 deals. ~27 h.
#  1 train 24 h (warm start, new run folder: fresh optimizer and buffer, so every target in the buffer is 3200/8);
#  2 pick the best of the last three checkpoints (150 games each vs 360 at 800/4);
#  3 1,000 games at the play settings (1600 sims K=4): new net + Gumbel search vs 360 + current search;
#  4 400 games at 1600/4: new net vs exp 049 iteration 830 (both Gumbel search): did the cleaner targets help?
#  Stop training early: touch experiments/050-gumbel-3200-k8/net/STOP (the rest of the job still runs).
E=experiments/050-gumbel-3200-k8; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
P=experiments/049-gumbel-from-scratch/net/ckpt_iter830.pt
test -f $P || exit 2
caffeinate -i python scripts/train.py --engine full --gumbel --init $P --out $E/net --iters 100000 --games-per-iter 200 \
  --sims 3200 --K 8 --value-mode mix --value-lambda 0.25 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random \
  --eval-games 20 --save-every 10 --max-seconds 86400 --seed 10 > $E/train.log 2>&1 || { tail -n 20 $E/train.log; exit 7; }
tail -n 3 $E/train.log
caffeinate -i python $E/pick.py > $E/best.txt || exit 8
BEST=$(tail -n 1 $E/best.txt); echo "best checkpoint: $BEST"
caffeinate -i python scripts/h2h.py --a azg-search:$BEST:1600:4 --b az-search:$O:1600:4 --games 1000 --chunk 50 --procs 9 --out $E/final_1000.json || exit 9
caffeinate -i python scripts/h2h.py --a azg-search:$BEST:1600:4 --b azg-search:$P:1600:4 --games 400 --chunk 50 --procs 9 --out $E/vs049_400.json || exit 10
