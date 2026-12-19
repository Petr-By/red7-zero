# job 062: exp 026 variant: same PPO run but each update stops early once the policy moved too far (target KL 0.015).
# Job 061 showed KL rising to ~0.045 and 39% of moves clipped by iteration 30 = updates are large. ~60 min training,
# then a ladder with both PPO runs (last checkpoints), the best AlphaZero net and tree search 800, 300 games per pair.
export PATH="$HOME/.cargo/bin:$PATH"
E=experiments/026-ppo-baseline
caffeinate -i python scripts/train_ppo.py --out $E/run_seed0_kl015 --iters 5000 --envs 256 --decisions-per-iter 32768 \
  --procs 8 --eval-every 10 --eval-games 200 --save-every 25 --max-seconds 3600 --seed 0 --target-kl 0.015
A=$(ls $E/run_seed0/ckpt_iter*.pt | sort | tail -1); B=$(ls $E/run_seed0_kl015/ckpt_iter*.pt | sort | tail -1)
R="random,greedy,fair:800:5:value,az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4,ppo:$A,ppo:$B"
echo "roster: $R"
mkdir -p $E/ladder2
caffeinate -i python scripts/gauntlet.py --roster "$R" --games 300 --procs 8 --out $E/ladder2
python scripts/rating.py $E/ladder2/gauntlet.json --anchor random --boot 300
