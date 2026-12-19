# job 095 (exp 051): score head. Two arms warm-started from 360, identical except the score head, 6 h each, then
# 1,000-game matches at the play settings (1600 sims K=4). ~16 h.
#  1 rebuild + tests;  2 arm S: --score-beta 1.0 (score head trained; search value = v + 1.0 * clip(score/20, +-1.5));
#  3 arm C: control, same recipe without the score head;  4 S (score search) vs C, 1,000 games;
#  5 S (score search) vs 360, 1,000 games;  6 S with vs without the score term in the search, 400 games.
#  Both arms: lr 3e-4 (lower than 1e-3: L-067 warm-start drift), 800 sims K=2, lambda 0.25, 458 inputs, last checkpoints.
#  Stop an arm early: touch experiments/051-score-head/<S|C>/STOP.
export PATH="$HOME/.cargo/bin:$PATH"
(cd r7core && maturin develop --release -q) || exit 3
python -m pytest -q tests/test_full_rules.py tests/test_r7core.py tests/test_r7core_search.py tests/test_gumbel.py tests/test_score_head.py || exit 4
E=experiments/051-score-head; O=experiments/029-full-rules-first-agents/az/ckpt_iter360.pt
COMMON="--engine full --init $O --iters 100000 --games-per-iter 200 --sims 800 --K 2 --value-mode mix --value-lambda 0.25 --lr 3e-4 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random --eval-games 20 --save-every 10 --max-seconds 21600 --seed 11"
caffeinate -i python scripts/train.py $COMMON --score-beta 1.0 --out $E/S > $E/train_S.log 2>&1 || { tail -n 20 $E/train_S.log; exit 5; }
tail -n 2 $E/train_S.log
caffeinate -i python scripts/train.py $COMMON --out $E/C > $E/train_C.log 2>&1 || { tail -n 20 $E/train_C.log; exit 6; }
tail -n 2 $E/train_C.log
last() { ls $1/ckpt_iter*.pt | python -c "import re,sys; p=sys.stdin.read().split(); print(max(p, key=lambda x: int(re.search(r'iter(\d+)\.pt$', x).group(1))))"; }
S=$(last $E/S); C=$(last $E/C); echo "S=$S C=$C" | tee $E/ckpts.txt
caffeinate -i python scripts/h2h.py --a azs-search:$S:1600:4:1.0 --b az-search:$C:1600:4 --games 1000 --chunk 50 --procs 9 --out $E/S_vs_C_1000.json || exit 7
caffeinate -i python scripts/h2h.py --a azs-search:$S:1600:4:1.0 --b az-search:$O:1600:4 --games 1000 --chunk 50 --procs 9 --out $E/S_vs_360_1000.json || exit 8
caffeinate -i python scripts/h2h.py --a azs-search:$S:1600:4:1.0 --b az-search:$S:1600:4 --games 400 --chunk 50 --procs 9 --out $E/S_scoresearch_vs_plain_400.json || exit 9
