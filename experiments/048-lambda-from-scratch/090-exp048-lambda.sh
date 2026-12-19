# job 090 (exp 048, after 089): two arms FROM SCRATCH in parallel, 4.5 h each, same seed, current rules (give-up rule,
# known hand cards, 458 inputs), exp 029 recipe otherwise (800 sims, K=2, 200 games per iteration):
#   L25 = value target 0.75 * round + 0.25 * game (current);  L60 = 0.40 * round + 0.60 * game (proposed alternative).
# Ladder: L25 / L60 raw and with 200-sim search, plus 360 with 200-sim search as the reference; 200 games per pair.
E=experiments/048-lambda-from-scratch; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
COMMON="--engine full --iters 100000 --games-per-iter 200 --sims 800 --K 2 --value-mode mix --procs 4 --sp-batch 32 \
  --eval-every 100000 --eval-opponents random --eval-games 20 --save-every 10 --max-seconds 16200 --seed 7"
caffeinate -i python scripts/train.py $COMMON --value-lambda 0.25 --out $E/L25 > $E/trainL25.log 2>&1 &
caffeinate -i python scripts/train.py $COMMON --value-lambda 0.6 --out $E/L60 > $E/trainL60.log 2>&1 &
wait
tail -n 2 $E/trainL25.log $E/trainL60.log
A=$(ls $E/L25/ckpt_iter*.pt | sort -V | tail -1); B=$(ls $E/L60/ckpt_iter*.pt | sort -V | tail -1)
echo "L25=$A L60=$B ref=$O" | tee $E/nets.txt
R="random,az:$A,az:$B,az-search:$A:200:4,az-search:$B:200:4,az-search:$O:200:4"
caffeinate -i python scripts/fgauntlet.py --roster "$R" --games 200 --procs 9 --out $E/ladder
python scripts/rating.py $E/ladder/gauntlet.json --anchor random --boot 300 | tee $E/ratings.md
