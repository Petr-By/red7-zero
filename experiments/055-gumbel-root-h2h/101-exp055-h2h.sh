# job 101 (exp 055): head to head, Gumbel root vs current search, both with network 360 at 1600 sims K=4.
# 3,000 NEW games (seed 1; exp 049's 1,000 games used seed 0) -> pooled 4,000. ~3.2 h (1,000 games = 64 min).
E=experiments/055-gumbel-root-h2h; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
caffeinate -i python scripts/h2h.py --a azg-search:$O:1600:4 --b az-search:$O:1600:4 --games 3000 --chunk 50 --procs 9 --seed 1 --out $E/h2h_3000_seed1.json || exit 5
