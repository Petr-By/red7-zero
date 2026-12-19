# job 061: exp 026 PPO baseline (no tree search). ~110 min training (stops by time, resumable), then a 6-player ladder
# with the best AlphaZero net and honest tree search 800, 300 games per pair (~20 min). Total ~2.2 h.
export PATH="$HOME/.cargo/bin:$PATH"
E=experiments/026-ppo-baseline
python -c "import r7core; r7core.RState" || (cd r7core && maturin develop --release -q) || exit 3
python -m pytest -q tests/test_ppo.py || exit 4
caffeinate -i python scripts/train_ppo.py --out $E/run_seed0 --iters 5000 --envs 256 --decisions-per-iter 32768 \
  --procs 8 --eval-every 10 --eval-games 200 --save-every 25 --max-seconds 6600 --seed 0
LAST=$(ls $E/run_seed0/ckpt_iter*.pt | sort | tail -1)
N=$(ls $E/run_seed0/ckpt_iter*.pt | wc -l); MID=$(ls $E/run_seed0/ckpt_iter*.pt | sort | sed -n "$(( (N + 1) / 2 ))p")
R="random,greedy,fair:800:5:value,az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4,ppo:$MID,ppo:$LAST"
echo "roster: $R"
mkdir -p $E/ladder
caffeinate -i python scripts/gauntlet.py --roster "$R" --games 300 --procs 8 --out $E/ladder
python scripts/rating.py $E/ladder/gauntlet.json --anchor random --boot 300
