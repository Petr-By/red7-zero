mod full;
mod game;
mod search;
mod selfplay;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use game::*;
use full::{FRules, FState};
use search::{Params, Poll, Search};
use selfplay::{Cfg, Engine};

fn mask(v: &[u8]) -> u64 { v.iter().fold(0u64, |m, &c| m | (1u64 << c)) }

// ------------------------------------------------------------------ rules (for tests)

#[pyfunction]
#[pyo3(name = "summary")]
fn py_summary(pal: u64, rule: u8) -> (u8, u8) { game::summary(pal, rule) }

#[pyfunction]
#[pyo3(name = "qualifying")]
fn py_qualifying(pal: u64, rule: u8) -> u64 { game::qualifying(pal, rule) }

#[pyfunction]
#[pyo3(name = "legal_moves")]
fn py_legal_moves(hand: u64, my: u64, opp: u64, rule: u8) -> Vec<u16> {
    let m = game::legal_moves(hand, my, opp, rule);
    m.a[..m.n].to_vec()
}

/// A game state (see game.rs). Built from plain parts so tests can mirror Python GameStates.
#[pyclass]
#[derive(Clone)]
struct RState { s: State }

#[pymethods]
impl RState {
    #[new]
    #[pyo3(signature = (hands, pals, piles, canvas_top, canvas_set, deck, active, cur, scores, round_over=false, game_over=false, game_winner=-1))]
    fn new(hands: [u64; 2], pals: [u64; 2], piles: [u64; 2], canvas_top: u8, canvas_set: u64, deck: Vec<u8>,
           active: [bool; 2], cur: u8, scores: [i16; 2], round_over: bool, game_over: bool, game_winner: i8) -> Self {
        let mut d = [0u8; NC];
        d[..deck.len()].copy_from_slice(&deck);
        RState { s: State { hands, pals, piles, canvas_top, canvas_set, deck: d, deck_len: deck.len() as u8, deck_pos: 0,
                            active, cur, scores, round_over, game_over, game_winner } }
    }

    #[staticmethod]
    fn new_game(seed: u64) -> RState {
        let mut rng = SmallRng::seed_from_u64(seed);
        RState { s: new_round(None, &mut rng).unwrap() }
    }

    fn legal(&self) -> Vec<u16> { let m = self.s.legal(); m.a[..m.n].to_vec() }

    fn step(&self, a: u16) -> RState { RState { s: self.s.step(a) } }

    fn determinize(&self, seed: u64) -> RState {
        let mut rng = SmallRng::seed_from_u64(seed);
        RState { s: self.s.determinize(&mut rng) }
    }

    fn obs<'py>(&self, py: Python<'py>, pov: usize) -> Bound<'py, PyArray1<f32>> {
        let mut v = vec![0f32; 208];
        self.s.obs(pov, &mut v);
        v.into_pyarray_bound(py)
    }

    /// (hands, pals, piles, canvas_top, canvas_set, remaining draw deck, active, cur, scores, round_over, game_over, game_winner)
    fn parts(&self) -> ([u64; 2], [u64; 2], [u64; 2], u8, u64, Vec<u8>, [bool; 2], u8, [i16; 2], bool, bool, i8) {
        let s = &self.s;
        (s.hands, s.pals, s.piles, s.canvas_top, s.canvas_set, s.deck[s.deck_pos as usize..s.deck_len as usize].to_vec(),
         s.active, s.cur, s.scores, s.round_over, s.game_over, s.game_winner)
    }
}

// ------------------------------------------------------------------ one search (bots, tests)

#[pyclass]
struct Searcher { p: Params, rng_seed: u64, search: Option<Search<State>> }

fn req_to_py<'py, G: search::Game>(py: Python<'py>, s: &Search<G>) -> (Bound<'py, PyArray1<f32>>, Vec<u16>) {
    (s.req_obs.to_vec().into_pyarray_bound(py), s.req_legal.clone())
}

#[pymethods]
impl Searcher {
    #[new]
    #[pyo3(signature = (sims=200, k=4, c_puct=1.0, alpha=0.3, eps=0.25, temp=1.0, noise=true, seed=0, exact=true))]
    fn new(sims: usize, k: usize, c_puct: f64, alpha: f64, eps: f64, temp: f64, noise: bool, seed: u64, exact: bool) -> Self {
        Searcher { p: Params { sims, k, c_puct, alpha, eps, temp, noise, rollout: false, exact, table: false, minmax: false, gumbel: false, gumbel_m: 16, c_visit: 50.0, c_scale: 1.0, z_lambda: 0.0, z_nu: 3.0, z_eps: 0.005, z_tau: 0.0, peek: 0, redeal: true, score_beta: 0.0 }, rng_seed: seed, search: None }
    }

    /// Start a decision at `state` (the mover's real state; hidden cards are re-dealt). Returns the first request.
    fn begin<'py>(&mut self, py: Python<'py>, state: &RState) -> (Bound<'py, PyArray1<f32>>, Vec<u16>) {
        let mut s = Search::new(state.s, self.p, SmallRng::seed_from_u64(self.rng_seed));
        self.rng_seed = self.rng_seed.wrapping_add(0x9E3779B97F4A7C15);
        let r = s.poll(None);
        debug_assert!(r == Poll::Need);
        let out = req_to_py(py, &s);
        self.search = Some(s);
        out
    }

    /// Send the answer to the last request: priors over the requested legal moves and the value.
    /// Returns the next request, or None when the search is finished.
    fn answer<'py>(&mut self, py: Python<'py>, priors: PyReadonlyArray1<f32>, value: f32)
        -> PyResult<Option<(Bound<'py, PyArray1<f32>>, Vec<u16>)>> {
        let s = self.search.as_mut().expect("begin first");
        let r = s.poll(Some((priors.as_slice()?, value)));
        Ok(if r == Poll::Need { Some(req_to_py(py, s)) } else { None })
    }

    /// (legal action indices of the root, policy over them, number of leak warnings)
    fn result(&self) -> (Vec<u16>, Vec<f32>, u32) {
        let s = self.search.as_ref().expect("begin first");
        (s.root_legal.clone(), s.policy.clone(), s.leaks)
    }
    /// Per root move (same order as result()): value averaged over the deals, each deal weighted equally, from the
    /// mover's side (NaN if never visited). Choosing by this avoids deals "voting" with visit counts.
    fn values(&self) -> Vec<f32> {
        self.search.as_ref().expect("begin first").qmean.clone()
    }
}

// ------------------------------------------------------------------ batched self-play

#[pyclass]
struct SelfPlay { eng: Engine<State> }

#[pymethods]
impl SelfPlay {
    #[new]
    #[pyo3(signature = (seeds, sims=200, k=4, temp_moves=30, c_puct=1.0, alpha=0.3, eps=0.25, batch=16,
                        value_mode="mix", value_lambda=0.5, noise=true))]
    fn new(seeds: Vec<u64>, sims: usize, k: usize, temp_moves: usize, c_puct: f64, alpha: f64, eps: f64, batch: usize,
           value_mode: &str, value_lambda: f64, noise: bool) -> PyResult<Self> {
        let vm = match value_mode { "game" => 0, "round" => 1, "mix" => 2,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("value_mode must be game, round or mix")) };
        let cfg = Cfg { params: Params { sims, k, c_puct, alpha, eps, temp: 1.0, noise, rollout: false, exact: true, table: false, minmax: false, gumbel: false, gumbel_m: 16, c_visit: 50.0, c_scale: 1.0, z_lambda: 0.0, z_nu: 3.0, z_eps: 0.005, z_tau: 0.0, peek: 0, redeal: true, score_beta: 0.0 }, temp_moves, value_mode: vm, value_lambda };
        Ok(SelfPlay { eng: Engine::new(&seeds, cfg, batch, ()) })
    }

    /// All pending evaluation requests: (obs [B,208] f32, legal action indices flat i32, offsets [B+1] i64),
    /// or None when every game is finished.
    fn requests<'py>(&self, py: Python<'py>)
        -> PyResult<Option<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i64>>)>> {
        let b = self.eng.n_active();
        if b == 0 { return Ok(None); }
        let mut obs = Vec::with_capacity(b * 208);
        let mut legal: Vec<i32> = Vec::with_capacity(b * 24);
        let mut offs: Vec<i64> = Vec::with_capacity(b + 1);
        offs.push(0);
        for i in 0..b {
            let (o, l) = self.eng.request_of(i);
            obs.extend_from_slice(o);
            legal.extend(l.iter().map(|&x| x as i32));
            offs.push(legal.len() as i64);
        }
        let obs = obs.into_pyarray_bound(py).reshape([b, 208])?;
        Ok(Some((obs, legal.into_pyarray_bound(py), offs.into_pyarray_bound(py))))
    }

    /// Answers in the same order: priors over each request's legal moves (flat, f32) and one value per request.
    fn submit(&mut self, priors: PyReadonlyArray1<f32>, values: PyReadonlyArray1<f32>) -> PyResult<()> {
        let b = self.eng.n_active();
        let mut offs = Vec::with_capacity(b + 1);
        offs.push(0usize);
        for i in 0..b { let (_, l) = self.eng.request_of(i); offs.push(offs[i] + l.len()); }
        let pr = priors.as_slice()?;
        if pr.len() != offs[b] || values.len()? != b {
            return Err(pyo3::exceptions::PyValueError::new_err("answer sizes do not match the requests"));
        }
        self.eng.submit(pr, &offs, values.as_slice()?);
        Ok(())
    }

    fn finished(&self) -> bool { self.eng.finished() }

    /// Finished games in seed order: dicts with obs [n,208], legal (flat), legal_off [n+1], policy (flat over the
    /// legal moves), value [n], winner, scores, insufficient, leaks.
    fn results<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for i in 0..self.eng.n_games() {
            let r = self.eng.take_result(i).expect("game not finished");
            let n = r.examples.len();
            let mut obs = Vec::with_capacity(n * 208);
            let mut legal: Vec<i32> = Vec::new();
            let mut pol: Vec<f32> = Vec::new();
            let mut offs: Vec<i64> = vec![0];
            for ex in &r.examples {
                obs.extend_from_slice(&ex.obs);
                legal.extend(ex.legal.iter().map(|&x| x as i32));
                pol.extend_from_slice(&ex.policy);
                offs.push(legal.len() as i64);
            }
            let d = PyDict::new_bound(py);
            d.set_item("obs", obs.into_pyarray_bound(py).reshape([n, 208])?)?;
            d.set_item("legal", legal.into_pyarray_bound(py))?;
            d.set_item("legal_off", offs.into_pyarray_bound(py))?;
            d.set_item("policy", pol.into_pyarray_bound(py))?;
            d.set_item("value", r.values.into_pyarray_bound(py))?;
            d.set_item("winner", r.winner)?;
            d.set_item("scores", (r.scores[0], r.scores[1]))?;
            d.set_item("insufficient", r.insufficient)?;
            d.set_item("leaks", r.leaks)?;
            out.push(d);
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ FULL RULES (full.rs)

fn bits_list(m: u64) -> Vec<u8> { (0..49u8).filter(|&c| (m >> c) & 1 == 1).collect() }

/// Full-rules game state (advanced + action rules). Actions 0..295, observation 311 numbers (see full.rs).
#[pyclass]
#[derive(Clone)]
struct FGame { s: FState }

#[pymethods]
impl FGame {
    #[staticmethod]
    #[pyo3(signature = (seed, actions=true, target=40, canvas_after7=true, draw_on_7canvas=false, one_needs_more=true,
                        stay_after_action=true, give_up_mid_turn=true))]
    fn new_game(seed: u64, actions: bool, target: i16, canvas_after7: bool, draw_on_7canvas: bool, one_needs_more: bool,
                stay_after_action: bool, give_up_mid_turn: bool) -> FGame {
        let mut rng = SmallRng::seed_from_u64(seed);
        let rules = FRules { actions, target, canvas_after7, draw_on_7canvas, one_needs_more, stay_after_action,
                             give_up_mid_turn };
        FGame { s: FState::new_round(None, rules, &mut rng).unwrap() }
    }
    /// next round (or the game ends on points if no round can be dealt)
    fn next_round(&self, seed: u64) -> FGame { let mut rng = SmallRng::seed_from_u64(seed); FGame { s: self.s.next_round(&mut rng) } }
    fn legal(&self) -> Vec<u16> { let m = self.s.legal(); m.a[..m.n].to_vec() }
    fn step(&self, a: u16) -> FGame { FGame { s: self.s.step(a) } }
    fn determinize(&self, seed: u64) -> FGame { let mut rng = SmallRng::seed_from_u64(seed); FGame { s: self.s.determinize(&mut rng) } }
    /// exp 068 (tests): determinize, with the opponent's cards in `mask` known to the mover
    fn determinize_peek(&self, seed: u64, mask: u64) -> FGame {
        let mut rng = SmallRng::seed_from_u64(seed); FGame { s: self.s.determinize_peek(&mut rng, mask) }
    }
    fn obs<'py>(&self, py: Python<'py>, pov: usize) -> Bound<'py, PyArray1<f32>> {
        let mut v = vec![0f32; full::F_OBS]; self.s.obs(pov, &mut v); v.into_pyarray_bound(py)
    }
    fn check_cards(&self) -> PyResult<()> { self.s.check_cards().map_err(pyo3::exceptions::PyAssertionError::new_err) }
    #[getter] fn cur(&self) -> u8 { self.s.cur }
    #[getter] fn phase(&self) -> u8 { self.s.phase }
    #[getter] fn round_over(&self) -> bool { self.s.round_over }
    #[getter] fn game_over(&self) -> bool { self.s.game_over }
    #[getter] fn game_winner(&self) -> i8 { self.s.game_winner }
    #[getter] fn insufficient(&self) -> bool { self.s.insufficient }
    #[getter] fn scores(&self) -> (i16, i16) { (self.s.scores[0], self.s.scores[1]) }
    #[getter] fn active(&self) -> (bool, bool) { (self.s.active[0], self.s.active[1]) }
    #[getter] fn rule(&self) -> u8 { self.s.rule() }
    #[getter] fn canvas_top(&self) -> Option<u8> { if self.s.canvas_top == full::REF { None } else { Some(self.s.canvas_top) } }
    #[getter] fn deck_size(&self) -> u8 { self.s.deck_size() }
    #[getter] fn trig(&self) -> u8 { self.s.trig }
    fn hand(&self, p: usize) -> Vec<u8> { bits_list(self.s.hands[p]) }
    /// cards in player p's hand that both players know (drawn from the public deck top)
    fn known_hand(&self, p: usize) -> Vec<u8> { bits_list(self.s.pubh[p] & self.s.hands[p]) }
    fn palette(&self, p: usize) -> Vec<u8> { bits_list(self.s.pals[p]) }
    fn pile(&self, p: usize) -> Vec<u8> { bits_list(self.s.piles[p]) }
    fn canvas_cards(&self) -> Vec<u8> { bits_list(self.s.canvas_set) }
    /// public cards on top of the deck, next draw first
    fn known_top(&self) -> Vec<u8> { (0..self.s.known).map(|i| self.s.deck[(self.s.dpos + i) as usize]).collect() }
    fn winning(&self, p: usize) -> bool { self.s.winning(p) }
    fn qualifying(&self, p: usize) -> Vec<u8> { bits_list(game::qualifying(self.s.pals[p], self.s.rule())) }
    /// Build the position as seen by one player (that player becomes seat 0 and is to move): own hand, both
    /// palettes, canvas (top + all cards discarded this round), score piles, scores, opponent hand size, deck size,
    /// phase (0 main, 1 seven, 2 five, 3 one, 4 canvas), trig (the 7 whose action is pending), public deck-top cards.
    /// Unseen cards are dealt at random to the opponent's hand and the deck; the honest search re-deals them anyway.
    /// cur = 1: the opponent (seat 1) is to move in `phase`/`trig` (an evaluation during the opponent's turn: sample
    /// several seeds and search each deal with redeal=false, so the viewer's own hand stays the real one).
    #[staticmethod]
    #[pyo3(signature = (hand, my_pal, opp_pal, canvas_top, canvas_cards, piles_me, piles_opp, scores, opp_hand_n,
                        deck_n, phase=0, trig=0, known_top=vec![], seed=0, actions=true, cur=0, opp_known=vec![],
                        my_known=vec![], stay=false))]
    fn from_view(hand: Vec<u8>, my_pal: Vec<u8>, opp_pal: Vec<u8>, canvas_top: Option<u8>, canvas_cards: Vec<u8>,
                 piles_me: Vec<u8>, piles_opp: Vec<u8>, scores: (i16, i16), opp_hand_n: usize, deck_n: usize,
                 phase: u8, trig: u8, known_top: Vec<u8>, seed: u64, actions: bool, cur: u8, opp_known: Vec<u8>,
                 my_known: Vec<u8>, stay: bool) -> (FGame, i32) {
        use rand::seq::SliceRandom;
        let mut rng = SmallRng::seed_from_u64(seed);
        let rules = FRules { actions, ..FRules::default() };
        let mut s = FState::new_round(None, rules, &mut rng).unwrap();
        s.hands = [mask(&hand), 0];
        s.pals = [mask(&my_pal), mask(&opp_pal)];
        s.piles = [mask(&piles_me), mask(&piles_opp)];
        s.canvas_set = mask(&canvas_cards);
        s.canvas_top = canvas_top.unwrap_or(full::REF);
        if let Some(c) = canvas_top { s.canvas_set |= 1u64 << c; }
        // opp_known: cards the opponent is known to hold (drawn from the public deck top); my_known: ours
        let ok = mask(&opp_known) & !s.hands[0];
        s.hands[1] = ok; s.pubh = [mask(&my_known) & s.hands[0], ok];
        let seen = s.hands[0] | s.pals[0] | s.pals[1] | s.piles[0] | s.piles[1] | s.canvas_set | mask(&known_top) | ok;
        let mut pool: Vec<u8> = (0..49u8).filter(|&c| (seen >> c) & 1 == 0).collect();
        pool.shuffle(&mut rng);
        let k = opp_hand_n.saturating_sub(ok.count_ones() as usize).min(pool.len());
        for &c in &pool[..k] { s.hands[1] |= 1u64 << c; }
        let mut deck: Vec<u8> = known_top.clone();
        deck.extend_from_slice(&pool[k..]);
        let d0 = 49usize;
        s.deck[d0..d0 + deck.len()].copy_from_slice(&deck);
        s.dpos = d0 as u8; s.dlen = (d0 + deck.len()) as u8; s.known = known_top.len() as u8;
        // stay: a 1 or 7 action triggered this turn (the player must end it winning); implied in those steps
        s.stay = stay || phase == 1 || phase == 3;
        s.cur = cur.min(1); s.phase = phase; s.trig = trig; s.scores = [scores.0, scores.1];
        s.active = [true, true]; s.round_over = false; s.game_over = false; s.game_winner = -1;
        // mismatch = cards we could not place (positive: more unseen cards than opponent hand + deck)
        let mismatch = (pool.len() as i32 - k as i32) - (deck_n as i32 - known_top.len() as i32);
        (FGame { s }, mismatch)
    }

    /// test helper: set hands/palettes/deck explicitly (deck = draw order), rule card (None = reference card)
    #[staticmethod]
    #[pyo3(signature = (hands, pals, deck, cur, canvas_top=None, scores=(0, 0), actions=true, known=0))]
    fn custom(hands: [Vec<u8>; 2], pals: [Vec<u8>; 2], deck: Vec<u8>, cur: u8, canvas_top: Option<u8>, scores: (i16, i16),
              actions: bool, known: u8) -> FGame {
        let mut rng = SmallRng::seed_from_u64(0);
        let rules = FRules { actions, ..FRules::default() };
        let mut s = FState::new_round(None, rules, &mut rng).unwrap();
        s.hands = [mask(&hands[0]), mask(&hands[1])];
        s.pals = [mask(&pals[0]), mask(&pals[1])];
        s.piles = [0, 0];
        s.canvas_set = 0;
        s.canvas_top = canvas_top.unwrap_or(full::REF);
        if let Some(c) = canvas_top { s.canvas_set = 1u64 << c; }
        let d0 = 49usize;
        s.deck[d0..d0 + deck.len()].copy_from_slice(&deck);
        s.dpos = d0 as u8; s.dlen = (d0 + deck.len()) as u8; s.known = known;
        s.cur = cur; s.scores = [scores.0, scores.1];
        // everything not placed goes to the score piles (so check_cards holds)
        let used = s.hands[0] | s.hands[1] | s.pals[0] | s.pals[1] | s.canvas_set | mask(&deck);
        s.piles[0] = !used & ((1u64 << 49) - 1);
        FGame { s }
    }
}

#[pyclass]
struct FSearcher { p: Params, rng_seed: u64, search: Option<Search<FState>> }

#[pymethods]
impl FSearcher {
    #[new]
    #[pyo3(signature = (sims=200, k=4, c_puct=1.0, alpha=0.3, eps=0.25, temp=1.0, noise=true, seed=0, rollout=false, exact=true,
                        redeal=true, minmax=false, table=false, gumbel=false, gumbel_m=16, c_visit=50.0, c_scale=1.0, score_beta=0.0,
                        z_lambda=0.0, z_nu=3.0, z_eps=0.005, z_tau=0.0))]
    fn new(sims: usize, k: usize, c_puct: f64, alpha: f64, eps: f64, temp: f64, noise: bool, seed: u64, rollout: bool, exact: bool,
           redeal: bool, minmax: bool, table: bool, gumbel: bool, gumbel_m: usize, c_visit: f64, c_scale: f64, score_beta: f64,
           z_lambda: f64, z_nu: f64, z_eps: f64, z_tau: f64) -> Self {
        FSearcher { p: Params { sims, k, c_puct, alpha, eps, temp, noise, rollout, exact, table, minmax, gumbel, gumbel_m,
                                c_visit, c_scale, z_lambda, z_nu, z_eps, z_tau, peek: 0, redeal, score_beta }, rng_seed: seed, search: None }
    }
    /// rollout mode only: run the whole search at once -> (root legal actions, policy, leak warnings)
    fn run_rollout(&mut self, state: &FGame) -> (Vec<u16>, Vec<f32>, u32) {
        let mut s = Search::new(state.s, self.p, SmallRng::seed_from_u64(self.rng_seed));
        self.rng_seed = self.rng_seed.wrapping_add(0x9E3779B97F4A7C15);
        let r = s.poll(None);
        assert!(r == Poll::Done, "run_rollout needs rollout=true");
        (s.root_legal.clone(), s.policy.clone(), s.leaks)
    }
    fn begin<'py>(&mut self, py: Python<'py>, state: &FGame) -> (Bound<'py, PyArray1<f32>>, Vec<u16>) {
        let mut s = Search::new(state.s, self.p, SmallRng::seed_from_u64(self.rng_seed));
        self.rng_seed = self.rng_seed.wrapping_add(0x9E3779B97F4A7C15);
        let _ = s.poll(None);
        let out = req_to_py(py, &s);
        self.search = Some(s);
        out
    }
    fn answer<'py>(&mut self, py: Python<'py>, priors: PyReadonlyArray1<f32>, value: f32)
        -> PyResult<Option<(Bound<'py, PyArray1<f32>>, Vec<u16>)>> {
        let s = self.search.as_mut().expect("begin first");
        let r = s.poll(Some((priors.as_slice()?, value)));
        Ok(if r == Poll::Need { Some(req_to_py(py, s)) } else { None })
    }
    fn result(&self) -> (Vec<u16>, Vec<f32>, u32) {
        let s = self.search.as_ref().expect("begin first");
        (s.root_legal.clone(), s.policy.clone(), s.leaks)
    }
    /// Per root move (same order as result()): value averaged over the deals, each deal weighted equally, from the
    /// mover's side (NaN if never visited). Choosing by this avoids deals "voting" with visit counts.
    fn values(&self) -> Vec<f32> {
        self.search.as_ref().expect("begin first").qmean.clone()
    }
    /// Gumbel search (gumbel=True): index into result()'s moves of the selected move (None otherwise).
    fn chosen(&self) -> Option<usize> { self.search.as_ref().expect("begin first").chosen }
    /// Total root visits per move over the deals (same order as result()).
    fn visit_counts(&self) -> Vec<f32> { self.search.as_ref().expect("begin first").visit_totals() }
    /// Noise-aware Gumbel root (z_lambda > 0, exp 058): (z, standard error) per root move, same order as result();
    /// NaN where not computed (option inactive: z_lambda 0, no Gumbel root, K < 2, or < 2 moves visited in every deal).
    /// exp 068 (measurement only): opponent card ids (bit mask over the 49 cards) the mover "knows" in every re-deal
    /// of the following searches (0 = honest, the default). Callable between decisions.
    fn set_peek(&mut self, mask: u64) { self.p.peek = mask; }
    fn root_z(&self) -> (Vec<f64>, Vec<f64>) {
        let s = self.search.as_ref().expect("begin first");
        (s.root_z.clone(), s.root_se.clone())
    }
}

/// The noise-aware Gumbel root formula on its own (exp 058; for tests): qdeal[deal][move] (NaN = unvisited), logits,
/// gumbel draws, v_mix, lambda, nu, eps, tau (shrinkage, exp 059; 0 = off) -> (score, z, se, chosen) or None.
#[pyfunction]
fn noise_aware_root(qdeal: Vec<Vec<f64>>, logits: Vec<f64>, g: Vec<f64>, v_mix: f64, lambda: f64, nu: f64, eps: f64,
                    tau: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, usize)> {
    search::noise_aware_root(&qdeal, &logits, &g, v_mix, lambda, nu, eps, tau)
}

#[pyclass]
struct FSelfPlay { eng: Engine<FState> }

#[pymethods]
impl FSelfPlay {
    #[new]
    #[pyo3(signature = (seeds, sims=200, k=4, temp_moves=30, c_puct=1.0, alpha=0.3, eps=0.25, batch=16,
                        value_mode="mix", value_lambda=0.25, noise=true, actions=true, target=40, gumbel=false, score_beta=0.0,
                        z_lambda=0.0, z_tau=0.0))]
    fn new(seeds: Vec<u64>, sims: usize, k: usize, temp_moves: usize, c_puct: f64, alpha: f64, eps: f64, batch: usize,
           value_mode: &str, value_lambda: f64, noise: bool, actions: bool, target: i16, gumbel: bool, score_beta: f64,
           z_lambda: f64, z_tau: f64) -> PyResult<Self> {
        let vm = match value_mode { "game" => 0, "round" => 1, "mix" => 2,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("value_mode must be game, round or mix")) };
        let cfg = Cfg { params: Params { sims, k, c_puct, alpha, eps, temp: 1.0, noise, rollout: false, exact: true, table: full::round_table_set(), minmax: false, gumbel, gumbel_m: 16, c_visit: 50.0, c_scale: 1.0, z_lambda, z_nu: 3.0, z_eps: 0.005, z_tau, peek: 0, redeal: true, score_beta }, temp_moves, value_mode: vm, value_lambda };
        let rules = FRules { actions, target, ..FRules::default() };
        Ok(FSelfPlay { eng: Engine::new(&seeds, cfg, batch, rules) })
    }
    fn requests<'py>(&self, py: Python<'py>)
        -> PyResult<Option<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i64>>)>> {
        let b = self.eng.n_active();
        if b == 0 { return Ok(None); }
        let d = full::F_OBS;
        let mut obs = Vec::with_capacity(b * d);
        let mut legal: Vec<i32> = Vec::with_capacity(b * 24);
        let mut offs: Vec<i64> = vec![0];
        for i in 0..b {
            let (o, l) = self.eng.request_of(i);
            obs.extend_from_slice(o);
            legal.extend(l.iter().map(|&x| x as i32));
            offs.push(legal.len() as i64);
        }
        let obs = obs.into_pyarray_bound(py).reshape([b, d])?;
        Ok(Some((obs, legal.into_pyarray_bound(py), offs.into_pyarray_bound(py))))
    }
    fn submit(&mut self, priors: PyReadonlyArray1<f32>, values: PyReadonlyArray1<f32>) -> PyResult<()> {
        let b = self.eng.n_active();
        let mut offs = vec![0usize];
        for i in 0..b { let (_, l) = self.eng.request_of(i); offs.push(offs[i] + l.len()); }
        let pr = priors.as_slice()?;
        if pr.len() != offs[b] || values.len()? != b {
            return Err(pyo3::exceptions::PyValueError::new_err("answer sizes do not match the requests"));
        }
        self.eng.submit(pr, &offs, values.as_slice()?);
        Ok(())
    }
    fn finished(&self) -> bool { self.eng.finished() }
    fn results<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let d = full::F_OBS;
        let mut out = Vec::new();
        for i in 0..self.eng.n_games() {
            let r = self.eng.take_result(i).expect("game not finished");
            let n = r.examples.len();
            let mut obs = Vec::with_capacity(n * d);
            let mut legal: Vec<i32> = Vec::new();
            let mut pol: Vec<f32> = Vec::new();
            let mut offs: Vec<i64> = vec![0];
            for ex in &r.examples {
                obs.extend_from_slice(&ex.obs);
                legal.extend(ex.legal.iter().map(|&x| x as i32));
                pol.extend_from_slice(&ex.policy);
                offs.push(legal.len() as i64);
            }
            let dct = PyDict::new_bound(py);
            dct.set_item("obs", obs.into_pyarray_bound(py).reshape([n, d])?)?;
            dct.set_item("legal", legal.into_pyarray_bound(py))?;
            dct.set_item("legal_off", offs.into_pyarray_bound(py))?;
            dct.set_item("policy", pol.into_pyarray_bound(py))?;
            dct.set_item("value", r.values.into_pyarray_bound(py))?;
            dct.set_item("score", r.score_diffs.into_pyarray_bound(py))?;
            let rq: Vec<f32> = r.examples.iter().map(|e| e.root_q).collect();
            dct.set_item("root_q", rq.into_pyarray_bound(py))?;     // exp 062: search root value, mover's side
            let pv: Vec<u8> = r.examples.iter().map(|e| e.pov).collect();
            dct.set_item("pov", pv.into_pyarray_bound(py))?;          // exp 062: the mover of each example
            dct.set_item("winner", r.winner)?;
            dct.set_item("scores", (r.scores[0], r.scores[1]))?;
            dct.set_item("insufficient", r.insufficient)?;
            dct.set_item("leaks", r.leaks)?;
            out.push(dct);
        }
        Ok(out)
    }
}

/// Set (list of 1600 floats: expected game result for a vs b points at a round start, index a * 40 + b) or clear
/// (None) the round-value table of this process (full rules; exp 044).
#[pyfunction]
#[pyo3(signature = (table=None))]
fn set_round_table(table: Option<Vec<f32>>) -> PyResult<()> {
    if let Some(t) = &table {
        if t.len() != 1600 { return Err(pyo3::exceptions::PyValueError::new_err("round table needs 1600 values")); }
    }
    full::set_round_table(table);
    Ok(())
}

#[pymodule]
fn r7core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_round_table, m)?)?;
    m.add_function(wrap_pyfunction!(py_summary, m)?)?;
    m.add_function(wrap_pyfunction!(py_qualifying, m)?)?;
    m.add_function(wrap_pyfunction!(py_legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(noise_aware_root, m)?)?;
    m.add_class::<RState>()?;
    m.add_class::<Searcher>()?;
    m.add_class::<SelfPlay>()?;
    m.add_class::<FGame>()?;
    m.add_class::<FSearcher>()?;
    m.add_class::<FSelfPlay>()?;
    let _ = mask;
    Ok(())
}
