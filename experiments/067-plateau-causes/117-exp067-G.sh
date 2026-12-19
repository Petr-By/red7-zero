# job 117 (exp 067 arm G, capacity): grow C/1780 from 256x6 to 384x8 without changing its outputs, train 6 h with the
# unchanged recipe (fresh optimizer and buffer), then last checkpoint vs B0 = C/1780, 4,000 games. ~12-14 h.
E=experiments/067-plateau-causes; B0=experiments/066-longer-training/C/ckpt_iter1780.pt; H=384; B=8
test -f $B0 || exit 3
echo "STAGE tests"; t=$SECONDS
python -m pytest -q tests/test_grow_net.py || exit 4
echo "TIMING tests $((SECONDS - t)) s"
echo "STAGE grow"
python scripts/grow_net.py --ckpt $B0 --hidden $H --blocks $B --out $E/G/grown_${H}x${B}.pt | tee $E/grow.log || exit 5
echo "STAGE smoke"; t=$SECONDS
python scripts/h2h.py --a azgz-search:$E/G/grown_${H}x${B}.pt:200:2:3 --b azgz-search:$B0:200:2:3 --games 18 --chunk 18 --procs 9 --seed 99 --out $E/G_smoke.json || exit 6
echo "TIMING smoke $((SECONDS - t)) s"
echo "STAGE train_G"; t=$SECONDS
if [ ! -f $E/G/TRAINED ]; then
  caffeinate -i python scripts/train.py --engine full --init $E/G/grown_${H}x${B}.pt --hidden $H --blocks $B --iters 100000 --games-per-iter 200 --sims 800 --K 2 --value-mode mix --value-lambda 0.25 --lr 3e-4 --procs 9 --sp-batch 32 --eval-every 100000 --eval-opponents random --eval-games 20 --save-every 10 --max-seconds 21600 --seed 11 --out $E/G > $E/train_G.log 2>&1 || { tail -n 20 $E/train_G.log; exit 7; }
  touch $E/G/TRAINED
fi
echo "TIMING train_G $((SECONDS - t)) s"
echo "STAGE h2h_G"; t=$SECONDS
L=$(ls $E/G/ckpt_iter*.pt | python -c "import re,sys; p=sys.stdin.read().split(); print(max(p, key=lambda x: int(re.search(r'iter(\d+)\.pt$', x).group(1))))") || exit 8
echo "G=$L" | tee -a $E/ckpts.txt
caffeinate -i python scripts/h2h.py --a azgz-search:$L:1600:4:3 --b azgz-search:$B0:1600:4:3 --games 4000 --chunk 50 --procs 9 --seed 9 --out $E/G_vs_B0_4000.json || exit 9
echo "TIMING h2h_G $((SECONDS - t)) s"
