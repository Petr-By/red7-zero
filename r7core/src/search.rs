//! Honest PUCT search (mcts/honest_search.py) as a resumable state machine, generic over the game rules
//! (`Game`: the old advanced-draw-only State, or the full-rules FState where one player may decide several times
//! in a row).
//!
//! One decision = one `Search`. `poll(None)` yields the first evaluation request (the root, honest: only the
//! mover's own information); every later `poll(Some((priors over the requested legal moves, value)))` continues
//! until the next request or the end. K worlds are sampled with `determinize`; each gets its own tree and
//! sims/K simulations; root visit counts are summed. Values are stored from player 0's side and read from the side
//! of the player to move at each node, so turns with several consecutive decisions by one player work.
use crate::game::Moves;
use rand::rngs::SmallRng;
use rand::Rng;
use rand_distr::{Distribution, Gamma};

pub trait Game: Copy {
    const OBS: usize;
    fn legal(&self) -> Moves;
    fn step(&self, a: u16) -> Self;
    fn terminal(&self) -> bool;
    fn cur(&self) -> u8;
    fn obs(&self, pov: usize, out: &mut [f32]);
    fn determinize(&self, rng: &mut SmallRng) -> Self;
    /// exp 068: as determinize, but the opponent's cards in `peek` (card-id bit mask) are known to the mover
    fn determinize_peek(&self, rng: &mut SmallRng, _peek: u64) -> Self { self.determinize(rng) }
    /// value of a terminal state from player 0's side
    fn value0(&self) -> f64;
    /// same, with the round table for finished rounds (full rules only; exp 044)
    fn value0_table(&self) -> f64 { self.value0() }
    /// score difference (player 0 minus player 1) of a terminal state; full rules only (exp 051), else 0
    fn diff0(&self) -> f64 { 0.0 }
    /// A legal move whose network prior is not trustworthy (full rules: giving up in the canvas step while losing,
    /// legal only since 2026-10-24, L-062; nets trained before never saw it as an option). The search gives it a
    /// neutral prior 1/n so it is judged by its (exact, terminal) value, not by the network's instinct.
    fn untrusted_move(&self) -> Option<u16> { None }
}

impl Game for crate::game::State {
    const OBS: usize = 208;
    fn legal(&self) -> Moves { crate::game::State::legal(self) }
    fn step(&self, a: u16) -> Self { crate::game::State::step(self, a) }
    fn terminal(&self) -> bool { crate::game::State::terminal(self) }
    fn cur(&self) -> u8 { self.cur }
    fn obs(&self, pov: usize, out: &mut [f32]) { crate::game::State::obs(self, pov, out) }
    fn determinize(&self, rng: &mut SmallRng) -> Self { crate::game::State::determinize(self, rng) }
    fn value0(&self) -> f64 {
        if self.game_over { if self.game_winner == 0 { 1.0 } else { -1.0 } }
        else { ((self.scores[0] - self.scores[1]) as f64 / 20.0).tanh() }
    }
}

impl Game for crate::full::FState {
    const OBS: usize = crate::full::F_OBS;
    fn legal(&self) -> Moves { crate::full::FState::legal(self) }
    fn step(&self, a: u16) -> Self { crate::full::FState::step(self, a) }
    fn terminal(&self) -> bool { crate::full::FState::terminal(self) }
    fn cur(&self) -> u8 { self.cur }
    fn obs(&self, pov: usize, out: &mut [f32]) { crate::full::FState::obs(self, pov, out) }
    fn determinize(&self, rng: &mut SmallRng) -> Self { crate::full::FState::determinize(self, rng) }
    fn determinize_peek(&self, rng: &mut SmallRng, peek: u64) -> Self { crate::full::FState::determinize_peek(self, rng, peek) }
    fn value0(&self) -> f64 { crate::full::FState::value0(self) }
    fn value0_table(&self) -> f64 { crate::full::FState::value0_table(self) }
    fn diff0(&self) -> f64 { (self.scores[0] - self.scores[1]) as f64 }
    fn untrusted_move(&self) -> Option<u16> { crate::full::FState::untrusted_move(self) }
}

#[derive(Clone, Copy)]
pub struct Params {
    pub sims: usize,
    pub k: usize,
    pub c_puct: f64,
    pub alpha: f64,
    pub eps: f64,
    pub temp: f64,
    pub noise: bool,
    pub rollout: bool,   // no network: uniform priors, leaf value = one random playout to the end of the round
    pub exact: bool,     // forced moves expanded without a network call; without noise, every root move tried once
                         // (false = the original AlphaZero search, kept for the parity test with the Python search)
    pub table: bool,     // value finished rounds with the round table (full::ROUND_TABLE, exp 044) if one is set
    pub minmax: bool,    // rescale the children's values to [-1, 1] (worst..best sibling) before adding the prior bonus
                         // (MuZero-style), so small value gaps still steer the search when every option is near -1/+1
                         // (a recorded position: pass -0.90 vs discard -0.94 got 4% vs 90% of the visits; exp 043)
    pub gumbel: bool,    // Gumbel AlphaZero at the root (Danihelka et al. 2022; exp 049): candidates by Gumbel-Top-k on
                         // the prior logits, sequential halving of each deal's budget over them, final move by
                         // g + logit + sigma(q), policy (training target) = softmax(logit + sigma(completed q)). With
                         // noise the Gumbel draw explores (self-play); without noise g = 0 (play, analysis). PUCT below
                         // the root is unchanged. Recorded position (tests/data_gumbel.json): +14 line missed (prior 3%, visits follow prior).
    pub gumbel_m: usize, // number of root candidates (16)
    pub c_visit: f64,    // sigma(q) = (c_visit + max visits) * c_scale * (q + 1) / 2   (50, 1.0 as in the paper)
    pub c_scale: f64,
    pub redeal: bool,    // true: each of the K worlds re-deals what the mover cannot see (honest search). false: search
                         // the root position as given (one fixed deal; the caller samples deals itself, e.g. when
                         // evaluating the opponent's turn from one player's information)
    pub z_lambda: f64,   // exp 058: > 0 (with gumbel and K >= 2) = noise-aware final choice at the Gumbel root: each
                         // covered move's per-deal value difference to the best move, divided by its measured standard
                         // error across the deals (pooled variance with z_nu pseudo-deals, floor z_eps), gives z <= 0;
                         // policy = softmax(logit + z_lambda * z), move = argmax g + logit + z_lambda * z. 0 = off.
    pub z_nu: f64,
    pub z_eps: f64,
    pub peek: u64,       // exp 068 (measurement only): opponent card ids the mover "knows" in every re-deal (0 = honest)
    pub z_tau: f64,      // exp 059: > 0 = shrink every non-reference z by tau / sqrt(tau^2 + se^2) (0 = off)
    pub score_beta: f64, // exp 051: > 0 = the search's value is v + score_beta * clamp(score difference / 20, +-1.5)
                         // (linear points next to the squashed value). The caller passes leaf values on the same
                         // scale (network value + beta * clamped score head); finished rounds use the exact scores.
                         // 0 = the plain value (all earlier experiments).
}

/// Linear score term of the exp 051 utility: clamp(score difference / 20, -1.5, 1.5).
pub const SCORE_CLIP: f64 = 1.5;
#[inline] pub fn score_term(diff: f64) -> f64 { (diff / 20.0).clamp(-SCORE_CLIP, SCORE_CLIP) }

const NONE: u32 = u32::MAX;

struct Node {
    parent: u32,
    action: u16,
    prior: f32,
    visits: u32,
    vsum: f64,       // sum of values from player 0's side
    first: u32,
    nch: u16,
    expanded: bool,
    sidx: u32,
}

#[derive(PartialEq, Clone, Copy)]
enum Phase { Start, RootEval, Sim, Done }

#[derive(PartialEq)]
pub enum Poll { Need, Done }

pub struct Search<G: Game> {
    p: Params,
    rng: SmallRng,
    root: G,
    pub root_legal: Vec<u16>,
    root_priors: Vec<f64>,
    k: usize, base: usize, rem: usize, world_i: usize, sim_i: usize, nsims_world: usize,
    nodes: Vec<Node>,
    states: Vec<G>,
    path: Vec<u32>,
    visits: Vec<f64>,
    qsum: Vec<f64>,      // per root move: sum over deals of its mean value (root player's side), deals where visited
    qn: Vec<f64>,        // per root move: number of deals in which it was visited
    phase: Phase,
    leaf: u32,
    leaf_mover: u8,
    pub req_obs: Vec<f32>,
    pub req_legal: Vec<u16>,
    pub policy: Vec<f32>,
    pub qmean: Vec<f32>,   // per root move: value averaged over the deals, each deal weighted equally (NaN if never visited)
    pub leaks: u32,
    // Gumbel root (Params.gumbel)
    root_logits: Vec<f64>,
    gumbel_g: Vec<f64>,
    root_v: f64,           // network value of the root, root player's side
    sh_set: Vec<usize>,    // this deal's remaining candidates (root move indices)
    sh_queue: Vec<usize>,  // root moves still to visit in this halving phase (next = last)
    sh_phases: usize,
    sh_pick: Option<usize>,// root move of the simulation in progress
    final_cands: Vec<bool>,// union over deals of the last surviving candidates
    pub chosen: Option<usize>, // Gumbel: index (into root_legal) of the selected move
    root_qsum: f64,        // exp 062: sum over deals of the root's mean value (mover's side), deals with visits
    root_qn: f64,
    qdeal: Vec<Vec<f64>>,  // Gumbel: per deal, per root move: mean value in that deal (root player's side), NaN if unvisited
    pub root_z: Vec<f64>,  // noise-aware root (z_lambda > 0): z and standard error per root move (NaN when inactive)
    pub root_se: Vec<f64>,
}

/// Noise-aware Gumbel root (exp 058, Params.z_lambda). qdeal[w][j]: root move j's mean value in deal w (root player's
/// side; NaN = not visited in that deal); logits, g: root prior logits and Gumbel draws; v_mix: the completed value of
/// moves not visited in every deal; tau > 0 (exp 059): every non-reference z is shrunk by tau / sqrt(tau^2 + se^2) (se
/// is reported unshrunk). Returns (score per move = logit + lambda * z, z, se, chosen index), or None if fewer than two
/// moves were visited in every deal (or fewer than two deals).
pub fn noise_aware_root(qdeal: &[Vec<f64>], logits: &[f64], g: &[f64], v_mix: f64, lambda: f64, nu: f64, eps: f64,
                        tau: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, usize)> {
    let k = qdeal.len();
    let n = logits.len();
    if k < 2 { return None; }
    let kf = k as f64;
    let cov: Vec<usize> = (0..n).filter(|&j| qdeal.iter().all(|q| q[j].is_finite())).collect();
    if cov.len() < 2 { return None; }
    let qbar = |j: usize| qdeal.iter().map(|q| q[j]).sum::<f64>() / kf;
    let mut r = cov[0];
    for &j in cov.iter() { if qbar(j) > qbar(r) { r = j; } }
    let (mut dbar, mut s2) = (vec![0.0; n], vec![0.0; n]);
    let mut pool = 0.0;
    for &j in cov.iter() {
        if j == r { continue; }
        let d: Vec<f64> = qdeal.iter().map(|q| q[j] - q[r]).collect();
        let m = d.iter().sum::<f64>() / kf;
        dbar[j] = m;
        s2[j] = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (kf - 1.0);
        pool += s2[j];
    }
    pool /= (cov.len() - 1) as f64;
    let (mut z, mut se) = (vec![0.0; n], vec![0.0; n]);
    let qr = qbar(r);
    let covered: Vec<bool> = (0..n).map(|j| cov.contains(&j)).collect();
    for j in 0..n {
        if j == r { z[j] = 0.0; se[j] = eps; }
        else if covered[j] {
            let s2post = (nu * pool + (kf - 1.0) * s2[j]) / (nu + kf - 1.0);
            se[j] = (s2post / kf + eps * eps).sqrt();
            z[j] = dbar[j] / se[j];
        } else {
            se[j] = (pool / kf + eps * eps + 0.15 * 0.15).sqrt();
            z[j] = ((v_mix - qr) / se[j]).min(0.0);
        }
    }
    if tau > 0.0 {
        for j in 0..n { if j != r { z[j] *= tau / (tau * tau + se[j] * se[j]).sqrt(); } }
    }
    let score: Vec<f64> = (0..n).map(|j| logits[j] + lambda * z[j]).collect();
    let mut best = cov[0];
    for &j in cov.iter() { if g[j] + score[j] > g[best] + score[best] { best = j; } }
    Some((score, z, se, best))
}

#[inline]
fn side(player: u8) -> f64 { if player == 0 { 1.0 } else { -1.0 } }

/// Replace the prior of the state's untrusted move (if legal and not the only move) by 1/n, scaling the others so the
/// priors still sum to 1.
fn neutral_prior<G: Game>(s: &G, legal: &[u16], pr: &mut [f64]) {
    let n = legal.len();
    if n < 2 { return; }
    if let Some(a) = s.untrusted_move() {
        if let Some(j) = legal.iter().position(|&x| x == a) {
            let rest: f64 = pr.iter().enumerate().filter(|&(i, _)| i != j).map(|(_, &x)| x).sum();
            let target = 1.0 / n as f64;
            for (i, x) in pr.iter_mut().enumerate() {
                if i == j { *x = target; } else if rest > 0.0 { *x *= (1.0 - target) / rest; } else { *x = (1.0 - target) / (n - 1) as f64; }
            }
        }
    }
}

impl<G: Game> Search<G> {
    pub fn new(root: G, p: Params, rng: SmallRng) -> Search<G> {
        let k = p.k.max(1).min(p.sims.max(1));
        Search {
            p, rng, root, root_legal: Vec::new(), root_priors: Vec::new(),
            k, base: p.sims / k, rem: p.sims % k, world_i: 0, sim_i: 0, nsims_world: 0,
            nodes: Vec::with_capacity(4096), states: Vec::with_capacity(512), path: Vec::with_capacity(64),
            visits: Vec::new(), qsum: Vec::new(), qn: Vec::new(), phase: Phase::Start, leaf: 0, leaf_mover: 0,
            req_obs: vec![0.0; G::OBS], req_legal: Vec::new(), policy: Vec::new(), qmean: Vec::new(), leaks: 0,
            root_logits: Vec::new(), gumbel_g: Vec::new(), root_v: 0.0, sh_set: Vec::new(), sh_queue: Vec::new(),
            sh_phases: 0, sh_pick: None, final_cands: Vec::new(), chosen: None,
            qdeal: Vec::new(), root_z: Vec::new(), root_se: Vec::new(), root_qsum: 0.0, root_qn: 0.0,
        }
    }

    fn request(&mut self, s: &G) {
        s.obs(s.cur() as usize, &mut self.req_obs);
        let mv = s.legal();
        self.req_legal.clear();
        self.req_legal.extend_from_slice(&mv.a[..mv.n]);
    }

    pub fn poll(&mut self, ans: Option<(&[f32], f32)>) -> Poll {
        match self.phase {
            Phase::Start => {
                let r = self.root;
                self.request(&r);
                self.root_legal = self.req_legal.clone();
                self.visits = vec![0.0; self.root_legal.len()];
                self.qsum = vec![0.0; self.root_legal.len()];
                self.qn = vec![0.0; self.root_legal.len()];
                self.qdeal.clear();
                self.root_z = vec![f64::NAN; self.root_legal.len()];
                self.root_se = vec![f64::NAN; self.root_legal.len()];
                self.phase = Phase::RootEval;
                if self.p.rollout {
                    let n = self.root_legal.len();
                    let u = vec![1.0f32 / n as f32; n];
                    return self.poll(Some((&u, 0.0)));
                }
                Poll::Need
            }
            Phase::RootEval => {
                let (pr, rv) = ans.expect("root priors");
                let mut priors: Vec<f64> = pr.iter().map(|&x| x as f64).collect();
                if self.p.gumbel {
                    let r = self.root;
                    neutral_prior(&r, &self.root_legal, &mut priors);
                    let n = priors.len();
                    self.root_v = rv as f64;
                    self.root_logits = priors.iter().map(|&p| p.max(1e-12).ln()).collect();
                    self.gumbel_g = (0..n).map(|_| if self.p.noise {
                        let u: f64 = self.rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12); -(-u.ln()).ln()
                    } else { 0.0 }).collect();
                    self.final_cands = vec![false; n];
                    self.root_priors = priors;
                    self.begin_world(0);
                    return self.run();
                }
                if self.p.noise && priors.len() > 1 {
                    let g = Gamma::new(self.p.alpha, 1.0).unwrap();
                    let mut d: Vec<f64> = (0..priors.len()).map(|_| g.sample(&mut self.rng)).collect();
                    let sum: f64 = d.iter().sum();
                    for x in d.iter_mut() { *x /= sum; }
                    for (p, n) in priors.iter_mut().zip(d.iter()) { *p = (1.0 - self.p.eps) * *p + self.p.eps * n; }
                }
                let r = self.root;
                neutral_prior(&r, &self.root_legal, &mut priors);
                self.root_priors = priors;
                self.begin_world(0);
                self.run()
            }
            Phase::Sim => {
                let (pr, v) = ans.expect("leaf priors");
                self.expand_leaf(pr);
                // Mid-turn decision of the root player (e.g. the 5's extra card, the canvas step): use the priors but
                // not the value, and keep descending, so every simulation is evaluated at the END of the turn (a
                // half-finished turn is a poor place for a value guess; e.g. 5 -> 4 -> discard).
                if self.p.exact && !self.p.noise && self.leaf != 0 && self.same_turn_as_root(self.leaf) {
                    return self.run();
                }
                self.backprop(side(self.leaf_mover) * v as f64);
                self.sim_i += 1;
                self.run()
            }
            Phase::Done => Poll::Done,
        }
    }

    fn begin_world(&mut self, i: usize) {
        let w = if !self.p.redeal { self.root }
                else if self.p.peek != 0 { self.root.determinize_peek(&mut self.rng, self.p.peek) }
                else { self.root.determinize(&mut self.rng) };
        let mv = w.legal();
        if mv.n != self.root_legal.len() || mv.a[..mv.n] != self.root_legal[..] { self.leaks += 1; }
        self.nodes.clear();
        self.states.clear();
        self.states.push(w);
        self.nodes.push(Node { parent: NONE, action: 0, prior: 0.0, visits: 0, vsum: 0.0, first: 1,
                               nch: self.root_legal.len() as u16, expanded: true, sidx: 0 });
        for (j, &a) in self.root_legal.iter().enumerate() {
            self.nodes.push(Node { parent: 0, action: a, prior: self.root_priors[j] as f32, visits: 0, vsum: 0.0,
                                   first: 0, nch: 0, expanded: false, sidx: NONE });
        }
        self.nsims_world = self.base + if i < self.rem { 1 } else { 0 };
        self.sim_i = 0;
        if self.p.gumbel {
            // candidates: top-m root moves by g + logit (same draw for every deal)
            let n = self.root_legal.len();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| (self.gumbel_g[b] + self.root_logits[b]).partial_cmp(&(self.gumbel_g[a] + self.root_logits[a])).unwrap());
            idx.truncate(self.p.gumbel_m.max(1).min(n));
            self.sh_set = idx;
            self.sh_phases = (self.sh_set.len() as f64).log2().ceil().max(1.0) as usize;
            self.sh_pick = None;
            self.fill_phase();
        }
    }

    /// Visits for the current halving phase: every remaining candidate floor(budget / (phases * |set|)) times (at least
    /// once); with one candidate left, the rest of the deal's budget.
    fn fill_phase(&mut self) {
        let left = self.nsims_world.saturating_sub(self.sim_i);
        self.sh_queue.clear();
        if self.sh_set.len() <= 1 {
            let j = self.sh_set[0];
            for _ in 0..left.max(1) { self.sh_queue.push(j); }
            return;
        }
        let per = (self.nsims_world / (self.sh_phases * self.sh_set.len())).max(1);
        for _ in 0..per { for &j in self.sh_set.iter().rev() { self.sh_queue.push(j); } }
    }

    /// exp 062: the search's value of the root position from the mover's side, averaged over the deals (NaN if none).
    pub fn root_q(&self) -> f64 { if self.root_qn > 0.0 { self.root_qsum / self.root_qn } else { f64::NAN } }

    pub fn visit_totals(&self) -> Vec<f32> { self.visits.iter().map(|&v| v as f32).collect() }

    /// sigma(q): (c_visit + max visits) * c_scale * q mapped to [0, 1]
    fn sigma(&self, q: f64, max_n: f64) -> f64 { (self.p.c_visit + max_n) * self.p.c_scale * (q + 1.0) / 2.0 }

    /// Keep the better half of this deal's candidates by g + logit + sigma(q in this deal). sigma uses this deal's
    /// largest visit count times K (the visit scale of the final choice over all deals), so a deal's halving weighs
    /// values as strongly as the final selection does.
    fn halve(&mut self) {
        let sgn0 = side(self.states[self.nodes[0].sidx as usize].cur());
        let max_n = self.k as f64 * (0..self.root_legal.len()).map(|j| self.nodes[1 + j].visits).max().unwrap_or(0) as f64;
        let score = |s: &Self, j: usize| {
            let c = &s.nodes[1 + j];
            let q = if c.visits > 0 { sgn0 * c.vsum / c.visits as f64 } else { -1.0 };
            s.gumbel_g[j] + s.root_logits[j] + s.sigma(q, max_n)
        };
        let mut set = self.sh_set.clone();
        set.sort_by(|&a, &b| score(self, b).partial_cmp(&score(self, a)).unwrap());
        set.truncate((set.len() + 1) / 2);
        self.sh_set = set;
    }

    fn state_idx(&mut self, n: u32) -> usize {
        let si = self.nodes[n as usize].sidx;
        if si != NONE { return si as usize; }
        let (parent, action) = { let nd = &self.nodes[n as usize]; (nd.parent, nd.action) };
        let psi = self.nodes[parent as usize].sidx as usize;
        let ns = self.states[psi].step(action);
        self.states.push(ns);
        let idx = self.states.len() - 1;
        self.nodes[n as usize].sidx = idx as u32;
        idx
    }

    /// Node n is a decision of the root player inside the root's turn: every node from n up to the root belongs to
    /// the same player, and no turn change happened on the way (the turn ends when the player changes).
    fn same_turn_as_root(&self, n: u32) -> bool {
        let c0 = self.states[self.nodes[0].sidx as usize].cur();
        let mut i = n;
        loop {
            let nd = &self.nodes[i as usize];
            if nd.sidx == NONE || self.states[nd.sidx as usize].cur() != c0 { return false; }
            if i == 0 { return true; }
            i = nd.parent;
        }
    }

    fn select_child(&self, n: u32) -> u32 {
        let nd = &self.nodes[n as usize];
        let sgn = side(self.states[nd.sidx as usize].cur());
        let sqrt_parent = (nd.visits.max(1) as f64).sqrt();
        let cp = self.p.c_puct;
        // Without root noise (analysis, evaluation, play), try every move once, highest prior first, at the root and
        // at every later decision of the same turn (nothing hidden changes inside a turn; a turn has <= 4 decisions
        // with few options). A move with a near-zero prior is otherwise never visited when another move already has a
        // positive value (unvisited moves count as 0), even if it is clearly better. Seen in recorded games: a canvas
        // discard worth 8 points vs 3 (root), and 5 -> 4 -> discard worth 18 vs 10 (third decision of the turn).
        if n == 0 && self.p.gumbel {
            if let Some(j) = self.sh_pick { return 1 + j as u32; }
        }
        if !self.p.noise && self.p.exact && self.same_turn_as_root(n) {
            let mut pick: Option<u32> = None;
            for i in nd.first..nd.first + nd.nch as u32 {
                let c = &self.nodes[i as usize];
                if c.visits == 0 && pick.map_or(true, |j| c.prior > self.nodes[j as usize].prior) { pick = Some(i); }
            }
            if let Some(i) = pick { return i; }
        }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        if self.p.minmax {
            for i in nd.first..nd.first + nd.nch as u32 {
                let c = &self.nodes[i as usize];
                if c.visits > 0 { let q = sgn * c.vsum / c.visits as f64; lo = lo.min(q); hi = hi.max(q); }
            }
        }
        let parent_q = if nd.visits > 0 { sgn * nd.vsum / nd.visits as f64 } else { 0.0 };
        let norm = |q: f64| if hi - lo > 1e-9 { (2.0 * (q - lo) / (hi - lo) - 1.0).clamp(-1.0, 1.0) } else { 0.0 };
        let mut best = f64::NEG_INFINITY;
        let mut best_i = nd.first;
        for i in nd.first..nd.first + nd.nch as u32 {
            let c = &self.nodes[i as usize];
            let q = if !self.p.minmax {
                if c.visits > 0 { sgn * c.vsum / c.visits as f64 } else { 0.0 }
            } else if c.visits > 0 { norm(sgn * c.vsum / c.visits as f64) } else { norm(parent_q) };
            let u = cp * c.prior as f64 * sqrt_parent / (1.0 + c.visits as f64);
            let s = q + u;
            if s > best { best = s; best_i = i; }
        }
        best_i
    }

    /// v0 = value from player 0's side, added to every node on the path (ends the simulation's root pick).
    fn backprop(&mut self, v0: f64) {
        self.sh_pick = None;
        for &n in self.path.iter() {
            let nd = &mut self.nodes[n as usize];
            nd.visits += 1;
            nd.vsum += v0;
        }
    }

    fn expand_leaf(&mut self, pr: &[f32]) {
        let n = self.leaf;
        let first = self.nodes.len() as u32;
        let mut p: Vec<f64> = pr.iter().map(|&x| x as f64).collect();
        let si = self.nodes[n as usize].sidx;
        if si != NONE { let s = self.states[si as usize]; neutral_prior(&s, &self.req_legal, &mut p); }
        for (j, &a) in self.req_legal.iter().enumerate() {
            self.nodes.push(Node { parent: n, action: a, prior: p[j] as f32, visits: 0, vsum: 0.0, first: 0, nch: 0,
                                   expanded: false, sidx: NONE });
        }
        let nd = &mut self.nodes[n as usize];
        nd.first = first; nd.nch = self.req_legal.len() as u16; nd.expanded = true;
    }

    fn run(&mut self) -> Poll {
        loop {
            if self.sim_i >= self.nsims_world {
                let sgn0 = side(self.states[self.nodes[0].sidx as usize].cur());
                if self.nodes[0].visits > 0 {             // exp 062: the root's value in this deal (diagnostics only)
                    self.root_qsum += sgn0 * self.nodes[0].vsum / self.nodes[0].visits as f64; self.root_qn += 1.0;
                }
                if self.p.gumbel {
                    for &j in self.sh_set.iter() { self.final_cands[j] = true; }
                    let qd: Vec<f64> = (0..self.root_legal.len()).map(|j| {
                        let c = &self.nodes[1 + j];
                        if c.visits > 0 { sgn0 * c.vsum / c.visits as f64 } else { f64::NAN }
                    }).collect();
                    self.qdeal.push(qd);
                }
                for j in 0..self.root_legal.len() {
                    let c = &self.nodes[1 + j];
                    self.visits[j] += c.visits as f64;
                    if c.visits > 0 { self.qsum[j] += sgn0 * c.vsum / c.visits as f64; self.qn[j] += 1.0; }
                }
                self.world_i += 1;
                if self.world_i >= self.k { self.finish(); self.phase = Phase::Done; return Poll::Done; }
                self.begin_world(self.world_i);
                continue;
            }
            if self.p.gumbel && self.sh_pick.is_none() {
                if self.sh_queue.is_empty() {
                    if self.sh_set.len() > 1 { self.halve(); }
                    self.fill_phase();
                }
                self.sh_pick = self.sh_queue.pop();
            }
            self.path.clear();
            let mut n = 0u32;
            self.path.push(0);
            loop {
                if !self.nodes[n as usize].expanded { break; }
                let si = self.state_idx(n);
                if self.states[si].terminal() { break; }
                n = self.select_child(n);
                self.path.push(n);
            }
            let si = self.state_idx(n);
            let s = self.states[si];
            if s.terminal() {
                let v0 = self.terminal_value(&s);
                self.backprop(v0);
                self.sim_i += 1;
                continue;
            }
            {
                // Forced move (exactly one legal action, e.g. a forfeit with an empty hand): expand it without a
                // network evaluation and keep descending, so forced lines reach their real outcome (terminal score)
                // instead of stopping at a network guess one ply early.
                let mv = s.legal();
                if self.p.exact && mv.n == 1 {
                    self.req_legal = vec![mv.a[0]];
                    self.leaf = n;
                    self.expand_leaf(&[1.0]);
                    continue;                       // redo this simulation's descent through the forced move
                }
            }
            self.request(&s);
            self.leaf = n;
            self.leaf_mover = s.cur();
            if self.p.rollout {
                let k = self.req_legal.len();
                let u = vec![1.0f32 / k as f32; k];
                self.expand_leaf(&u);
                let v0 = self.playout(s);
                self.backprop(v0);
                self.sim_i += 1;
                continue;
            }
            self.phase = Phase::Sim;
            return Poll::Need;
        }
    }

    /// Random moves (never forfeit while anything else is legal) to the end of the round; value from player 0.
    fn playout(&mut self, mut s: G) -> f64 {
        for _ in 0..400 {
            if s.terminal() { break; }
            let mv = s.legal();
            let k = if mv.n > 1 && mv.a[..mv.n].contains(&0) { mv.n - 1 } else { mv.n };
            let opts: Vec<u16> = if k < mv.n { mv.a[..mv.n].iter().cloned().filter(|&a| a != 0).collect() } else { mv.a[..mv.n].to_vec() };
            let a = opts[self.rng.gen_range(0..opts.len())];
            s = s.step(a);
        }
        self.terminal_value(&s)
    }

    /// Value of a finished round/game from player 0's side, on the search's scale (with the score term if score_beta).
    fn terminal_value(&self, s: &G) -> f64 {
        let v = if self.p.table { s.value0_table() } else { s.value0() };
        if self.p.score_beta > 0.0 { v + self.p.score_beta * score_term(s.diff0()) } else { v }
    }

    fn finish(&mut self) {
        let n = self.visits.len();
        self.qmean = (0..n).map(|i| if self.qn[i] > 0.0 { (self.qsum[i] / self.qn[i]) as f32 } else { f32::NAN }).collect();
        if self.p.gumbel && n > 0 {
            // completed q: visited moves keep their deal-averaged value, unvisited ones get v_mix (Danihelka et al.)
            let max_n = self.visits.iter().cloned().fold(0.0, f64::max);
            let sum_n: f64 = self.visits.iter().sum();
            let (mut pq, mut pv) = (0.0, 0.0);
            for j in 0..n { if self.qn[j] > 0.0 { pq += self.root_priors[j] * self.qsum[j] / self.qn[j]; pv += self.root_priors[j]; } }
            let v_mix = if pv > 0.0 { (self.root_v + sum_n / pv * pq) / (1.0 + sum_n) } else { self.root_v };
            if self.p.z_lambda > 0.0 && self.k >= 2 {
                if let Some((score, z, se, best)) = noise_aware_root(&self.qdeal, &self.root_logits, &self.gumbel_g, v_mix,
                                                                     self.p.z_lambda, self.p.z_nu, self.p.z_eps,
                                                                     self.p.z_tau) {
                    let smax = score.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = score.iter().map(|&x| (x - smax).exp()).collect();
                    let tot: f64 = e.iter().sum();
                    self.policy = e.iter().map(|&x| (x / tot) as f32).collect();
                    self.root_z = z; self.root_se = se;
                    self.chosen = Some(best);
                    return;
                }
            }
            let cq: Vec<f64> = (0..n).map(|j| if self.qn[j] > 0.0 { self.qsum[j] / self.qn[j] } else { v_mix }).collect();
            let z: Vec<f64> = (0..n).map(|j| self.root_logits[j] + self.sigma(cq[j], max_n)).collect();
            let zmax = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|&x| (x - zmax).exp()).collect();
            let tot: f64 = e.iter().sum();
            self.policy = e.iter().map(|&x| (x / tot) as f32).collect();
            // final move: best g + logit + sigma(q) among the moves searched in every deal's last phase, and any
            // other visited move whose deal-averaged value is at least as good (deals can disagree on the survivor)
            let qbest = (0..n).filter(|&j| self.final_cands[j]).map(|j| cq[j]).fold(f64::NEG_INFINITY, f64::max);
            let mut best = None; let mut bs = f64::NEG_INFINITY;
            for j in 0..n {
                if !(self.final_cands[j] || (self.qn[j] > 0.0 && cq[j] >= qbest)) { continue; }
                let s = self.gumbel_g[j] + z[j];
                if s > bs { bs = s; best = Some(j); }
            }
            self.chosen = best.or(Some(0));
            return;
        }
        let mut pol = vec![0f32; n];
        if self.p.temp == 0.0 {
            let mx = self.visits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let tied: Vec<usize> = (0..n).filter(|&i| self.visits[i] == mx).collect();
            pol[tied[self.rng.gen_range(0..tied.len())]] = 1.0;
        } else {
            let inv = 1.0 / self.p.temp;
            let v: Vec<f64> = self.visits.iter().map(|&x| x.powf(inv)).collect();
            let tot: f64 = v.iter().sum();
            if tot > 0.0 { for i in 0..n { pol[i] = (v[i] / tot) as f32; } } else { for i in 0..n { pol[i] = v[i] as f32; } }
        }
        self.policy = pol;
    }
}
