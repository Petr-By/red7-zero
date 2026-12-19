# job 064: exp 026 B-040: does search at play time lift the PPO policy like it lifts the AlphaZero net (~+100, L-040)?
# PPO KL-limited iteration 1300 inside the same honest Rust search (200 sims, K=4), with the value converted to the
# score-difference scale (default) and unconverted (noshift); plus the AlphaZero net with and without search, the raw
# PPO policy, tree search 800, Greedy, Random. 8 players, 300 games per pair (~20-25 min).
export PATH="$HOME/.cargo/bin:$PATH"
E=experiments/026-ppo-baseline
AZ=experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt
P=$(ls $E/run_seed0_kl015/ckpt_iter*.pt | sort -V | tail -1)
echo "AZ=$AZ PPO=$P"
python -m pytest -q tests/test_ppo.py || exit 4
python scripts/evaluate.py ppo-search:$P:200:4 greedy --games 40 || exit 5
R="random,greedy,fair:800:5:value,az-honest:$AZ:200:4,az-raw:$AZ,ppo:$P,ppo-search:$P:200:4,ppo-search:$P:200:4:noshift"
echo "roster: $R"
mkdir -p $E/ladder4
caffeinate -i python scripts/gauntlet.py --roster "$R" --games 300 --procs 8 --out $E/ladder4
python scripts/rating.py $E/ladder4/gauntlet.json --anchor random --boot 300
