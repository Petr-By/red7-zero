# job 091 (exp 049): Gumbel AlphaZero from scratch. ~16 h.
#  1 rebuild + tests;  2 sanity: 360 with the Gumbel search vs 360 with the current search, 108 games at 800 sims K=2
#    (stop if Gumbel wins < 30%: something is broken);  3 train from scratch with --gumbel, 12 h, whole Mac;
#  4 pick the best of the last three checkpoints (150 games each vs 360);  5 1,000 games at the play settings
#    (1600 sims K=4): new net + Gumbel search vs 360 + current search;  6 1,000 games: 360 + Gumbel search vs 360.
export PATH="$HOME/.cargo/bin:$PATH"
(cd r7core && maturin develop --release -q) || exit 3
python -m pytest -q tests/test_full_rules.py tests/test_r7core.py tests/test_r7core_search.py tests/test_gumbel.py || exit 4
E=experiments/049-gumbel-from-scratch; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
caffeinate -i python scripts/h2h.py --a azg-search:$O:800:2 --b az-search:$O:800:2 --games 108 --chunk 12 --procs 9 --out $E/sanity.json || exit 5
python -c "import json,sys; r=json.load(open('$E/sanity.json')); print('sanity', r['win_rate_a']); sys.exit(0 if r['win_rate_a'] >= 0.30 else 6)" || exit 6
caffeinate -i python scripts/train.py --engine full --gumbel --out $E/net --iters 100000 --games-per-iter 200 --sims 800 \
  --K 2 --value-mode mix --value-lambda 0.25 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random \
  --eval-games 20 --save-every 10 --max-seconds 43200 --seed 9 > $E/train.log 2>&1 || { tail -n 20 $E/train.log; exit 7; }
tail -n 3 $E/train.log
BEST=$(caffeinate -i python $E/select.py) || exit 8
echo "best checkpoint: $BEST" | tee $E/best.txt
caffeinate -i python scripts/h2h.py --a azg-search:$BEST:1600:4 --b az-search:$O:1600:4 --games 1000 --chunk 50 --procs 9 --out $E/final_1000.json || exit 9
caffeinate -i python scripts/h2h.py --a azg-search:$O:1600:4 --b az-search:$O:1600:4 --games 1000 --chunk 50 --procs 9 --out $E/search_only_1000.json || exit 10
