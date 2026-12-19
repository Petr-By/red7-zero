# job 066: exp 029, first agents on the FULL rules (docs/RULES_FULL.md). Rebuild r7core (new full.rs), run the
# rules tests, then train in parallel (~2 h): PPO (no search, target KL 0.015, 2 procs) and AlphaZero (800 sims, K=2,
# value lambda 0.25, 7 procs). Then a ladder: random, tree search with random playouts 200/800/3200 sims (K=4),
# PPO raw + with 200-sim search, AlphaZero raw + with 200-sim search; 200 games per pair.
export PATH="$HOME/.cargo/bin:$PATH"
E=experiments/029-full-rules-first-agents
(cd r7core && maturin develop --release -q) || exit 3
python -m pytest -q tests/test_full_rules.py tests/test_r7core.py tests/test_ppo.py || exit 4
mkdir -p $E
caffeinate -i python scripts/train_ppo.py --rules full --out $E/ppo --iters 100000 --envs 256 --decisions-per-iter 32768 \
  --procs 2 --eval-every 25 --eval-games 200 --eval-opponents random,rollout:800:4 --save-every 25 --max-seconds 7000 \
  --target-kl 0.015 --seed 0 > $E/ppo.log 2>&1 &
caffeinate -i python scripts/train.py --engine full --out $E/az --iters 100000 --games-per-iter 200 --sims 800 --K 2 \
  --value-mode mix --value-lambda 0.25 --procs 7 --sp-batch 32 --eval-every 10 --eval-games 100 \
  --eval-opponents random,rollout:800:4 --save-every 10 --max-seconds 7000 --seed 0 > $E/az.log 2>&1 &
wait
tail -n 3 $E/ppo.log; tail -n 3 $E/az.log
P=$(ls $E/ppo/ckpt_iter*.pt | sort -V | tail -1); A=$(ls $E/az/ckpt_iter*.pt | sort -V | tail -1)
echo "PPO=$P AZ=$A"
R="random,rollout:200:4,rollout:800:4,rollout:3200:4,ppo:$P,ppo-search:$P:200:4,az:$A,az-search:$A:200:4"
caffeinate -i python scripts/fgauntlet.py --roster "$R" --games 200 --procs 8 --out $E/ladder
python scripts/rating.py $E/ladder/gauntlet.json --anchor random --boot 300
