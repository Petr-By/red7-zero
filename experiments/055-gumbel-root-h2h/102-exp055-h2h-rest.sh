# job 102 (exp 055): the remaining 750 of the 3,000 new games (job 101 was cut at 2,250 by a Mac restart at ~00:18).
# New seed (2) = new, independent deals; h2h.py cannot resume. ~1.3 h.
E=experiments/055-gumbel-root-h2h; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
caffeinate -i python scripts/h2h.py --a azg-search:$O:1600:4 --b az-search:$O:1600:4 --games 750 --chunk 50 --procs 9 --seed 2 --out $E/h2h_750_seed2.json || exit 5
