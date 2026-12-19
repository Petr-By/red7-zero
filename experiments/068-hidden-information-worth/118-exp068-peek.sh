# job 118 (exp 068): what is hidden information worth? Rebuild r7core (Params.peek), tests, then C/400 cheating
# variants vs the honest C/400, 2,000 games each: P (30% of card ids), H (whole opponent hand), X (everything). ~10-12 h.
export PATH="$HOME/.cargo/bin:$PATH"
E=experiments/068-hidden-information-worth; C=experiments/051-score-head/C/ckpt_iter400.pt
test -f $C || exit 2
echo "STAGE build"; t=$SECONDS
(cd r7core && maturin develop --release) || exit 3
echo "TIMING build $((SECONDS - t)) s"
echo "STAGE tests"; t=$SECONDS
python -m pytest -q tests || exit 4
echo "TIMING tests $((SECONDS - t)) s"
H0=azgz-search:$C:1600:4:3
echo "STAGE smoke"; t=$SECONDS
python scripts/h2h.py --a azgzp-search:$C:200:2:3:0.3 --b azgz-search:$C:200:2:3 --games 18 --chunk 18 --procs 9 --seed 99 --out $E/smoke_P.json || exit 5
python scripts/h2h.py --a azgzx-search:$C:200:2:3 --b azgz-search:$C:200:2:3 --games 18 --chunk 18 --procs 9 --seed 99 --out $E/smoke_X.json || exit 6
echo "TIMING smoke $((SECONDS - t)) s"
m() { echo "STAGE h2h_$1"; t=$SECONDS
  caffeinate -i python scripts/h2h.py --a $2 --b $H0 --games 2000 --chunk 50 --procs 9 --seed $3 --out $E/${1}_vs_honest_2000.json || return 1
  echo "TIMING h2h_$1 $((SECONDS - t)) s"; }
m P azgzp-search:$C:1600:4:3:0.3 10 || exit 7
m H azgzp-search:$C:1600:4:3:1 11 || exit 8
m X azgzx-search:$C:1600:4:3 12 || exit 9
