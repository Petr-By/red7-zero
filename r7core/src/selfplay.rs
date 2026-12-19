//! Self-play games driven by `Search`, advanced in lockstep so that all pending network evaluations
//! can be answered by ONE batched forward pass on the Python side (training/self_play.py: generate_games).
use crate::game::*;
use crate::full::{FRules, FState};
use crate::search::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

#[derive(Clone, Copy)]
pub struct Cfg {
    pub params: Params,
    pub temp_moves: usize,
    pub value_mode: u8,      // 0 game, 1 round, 2 mix
    pub value_lambda: f64,
}

pub struct Example { pub obs: Vec<f32>, pub legal: Vec<u16>, pub policy: Vec<f32>, pub pov: u8, pub round: u16,
                     pub root_q: f32 }   // exp 062: the search's root value, mover's side, averaged over the deals

pub struct GameResult {
    pub examples: Vec<Example>,
    pub values: Vec<f32>,
    pub score_diffs: Vec<f32>,   // exp 051: score difference after the position's round, mover's side, / 20 (unclipped)
    pub winner: i8,
    pub scores: [i16; 2],
    pub insufficient: bool,
    pub leaks: u32,
}

/// A game with rounds, playable by the self-play engine.
pub trait RoundGame: Game {
    type Rules: Copy;
    fn fresh(rules: Self::Rules, rng: &mut SmallRng) -> Self;
    /// next round, or the same state marked game over (on points) when no round can be dealt
    fn next(&self, rng: &mut SmallRng) -> Self;
    fn round_over(&self) -> bool;
    fn game_over(&self) -> bool;
    fn winner(&self) -> i8;
    fn scores(&self) -> [i16; 2];
    fn insufficient(&self) -> bool;
}

impl RoundGame for State {
    type Rules = ();
    fn fresh(_: (), rng: &mut SmallRng) -> Self { new_round(None, rng).expect("fresh deck") }
    fn next(&self, rng: &mut SmallRng) -> Self {
        match new_round(Some(self), rng) {
            Some(s) => s,
            None => {
                let mut s = *self;
                s.game_over = true;
                s.game_winner = if s.scores[0] > s.scores[1] { 0 } else if s.scores[1] > s.scores[0] { 1 } else { -1 };
                s
            }
        }
    }
    fn round_over(&self) -> bool { self.round_over }
    fn game_over(&self) -> bool { self.game_over }
    fn winner(&self) -> i8 { self.game_winner }
    fn scores(&self) -> [i16; 2] { self.scores }
    fn insufficient(&self) -> bool { false }
}

impl RoundGame for FState {
    type Rules = FRules;
    fn fresh(rules: FRules, rng: &mut SmallRng) -> Self { FState::new_round(None, rules, rng).expect("fresh deck") }
    fn next(&self, rng: &mut SmallRng) -> Self { self.next_round(rng) }
    fn round_over(&self) -> bool { self.round_over }
    fn game_over(&self) -> bool { self.game_over }
    fn winner(&self) -> i8 { self.game_winner }
    fn scores(&self) -> [i16; 2] { self.scores }
    fn insufficient(&self) -> bool { self.insufficient }
}

struct GameRun<G: RoundGame> {
    cfg: Cfg,
    state: G,
    rng: SmallRng,
    act_rng: SmallRng,
    search: Option<Search<G>>,
    move_count: usize,
    hist: Vec<Example>,
    round_scores: Vec<[i16; 2]>,
    insufficient: bool,
    leaks: u32,
    result: Option<GameResult>,
}

impl<G: RoundGame> GameRun<G> {
    fn new(seed: u64, cfg: Cfg, rules: G::Rules) -> GameRun<G> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let state = G::fresh(rules, &mut rng);
        GameRun { cfg, state, rng, act_rng: SmallRng::seed_from_u64(seed ^ 0x9E3779B97F4A7C15), search: None,
               move_count: 0, hist: Vec::new(), round_scores: Vec::new(), insufficient: false, leaks: 0, result: None }
    }

    fn done(&self) -> bool { self.result.is_some() }

    fn req(&self) -> (&[f32], &[u16]) { let s = self.search.as_ref().unwrap(); (&s.req_obs, &s.req_legal) }

    /// Advance until the next evaluation request (Need) or the end of the game (Done).
    fn poll(&mut self, mut ans: Option<(&[f32], f32)>) -> Poll {
        loop {
            if self.search.is_none() {
                if self.state.round_over() {
                    self.round_scores.push(self.state.scores());
                    if self.state.game_over() { self.finish_game(); return Poll::Done; }
                    let ns = self.state.next(&mut self.rng);
                    if ns.game_over() { // cannot deal another round: the game ends on points
                        self.insufficient = true;
                        self.state = ns;
                        self.finish_game();
                        return Poll::Done;
                    }
                    self.state = ns;
                    continue;
                }
                let tau = if self.move_count < self.cfg.temp_moves { 1.0 } else { 0.0 };
                let mut p = self.cfg.params;
                p.temp = tau;
                let seed = self.rng.gen::<u64>();
                self.search = Some(Search::new(self.state, p, SmallRng::seed_from_u64(seed)));
                ans = None;
            }
            let r = self.search.as_mut().unwrap().poll(ans.take());
            if r == Poll::Need { return Poll::Need; }
            // decision finished
            let s = self.search.take().unwrap();
            self.leaks += s.leaks;
            let pov = self.state.cur() as usize;
            let mut obs = vec![0f32; G::OBS];
            self.state.obs(pov, &mut obs);
            // Gumbel search: play its selected move (the Gumbel draw already explores); else sample from the policy
            let pick = if let Some(j) = s.chosen { j } else {
                let tot: f64 = s.policy.iter().map(|&x| x as f64).sum();
                let mut u = self.act_rng.gen::<f64>() * tot;
                let mut pick = s.policy.len() - 1;
                for (i, &x) in s.policy.iter().enumerate() { u -= x as f64; if u < 0.0 { pick = i; break; } }
                pick
            };
            let action = s.root_legal[pick];
            self.hist.push(Example { obs, legal: s.root_legal.clone(), policy: s.policy.clone(), pov: pov as u8,
                                     round: self.round_scores.len() as u16, root_q: s.root_q() as f32 });
            self.state = self.state.step(action);
            self.move_count += 1;
        }
    }

    fn finish_game(&mut self) {
        let winner = self.state.winner();
        let mut values = Vec::with_capacity(self.hist.len());
        let mut score_diffs = Vec::with_capacity(self.hist.len());
        for ex in &self.hist {
            let pov = ex.pov as usize;
            let game_v = if winner < 0 { 0.0 } else if winner as usize == pov { 1.0 } else { -1.0 };
            let sc = self.round_scores[ex.round as usize];
            // round table (full rules, exp 044) if set in this process, else tanh(score difference / 20)
            let round_v = crate::full::round_value(sc[pov], sc[1 - pov], 40, self.cfg.params.table);
            let v = match self.cfg.value_mode {
                0 => game_v,
                1 => round_v,
                _ => (1.0 - self.cfg.value_lambda) * round_v + self.cfg.value_lambda * game_v,
            };
            values.push(v as f32);
            score_diffs.push((sc[pov] - sc[1 - pov]) as f32 / 20.0);
        }
        self.result = Some(GameResult { examples: std::mem::take(&mut self.hist), values, score_diffs, winner,
                                        scores: self.state.scores(), insufficient: self.insufficient, leaks: self.leaks });
    }
}

pub struct Engine<G: RoundGame> {
    games: Vec<GameRun<G>>,
    pending: VecDeque<usize>,
    active: Vec<usize>,
    batch: usize,
}

impl<G: RoundGame> Engine<G> {
    pub fn new(seeds: &[u64], cfg: Cfg, batch: usize, rules: G::Rules) -> Engine<G> {
        let games: Vec<GameRun<G>> = seeds.iter().map(|&s| GameRun::new(s, cfg, rules)).collect();
        let mut e = Engine { pending: (0..games.len()).collect(), games, active: Vec::new(), batch: batch.max(1) };
        e.fill();
        e
    }

    fn fill(&mut self) {
        while self.active.len() < self.batch {
            let Some(i) = self.pending.pop_front() else { break };
            if self.games[i].poll(None) == Poll::Need { self.active.push(i); }
        }
    }

    pub fn n_active(&self) -> usize { self.active.len() }

    /// Pending requests of all active games, in a fixed order: (obs, legal moves).
    pub fn request_of(&self, pos: usize) -> (&[f32], &[u16]) { self.games[self.active[pos]].req() }

    /// Answers for the requests of the last `request_of` round (same order): priors over the legal moves, value.
    pub fn submit(&mut self, priors: &[f32], offs: &[usize], values: &[f32]) {
        let mut next = Vec::with_capacity(self.active.len());
        let cur = std::mem::take(&mut self.active);
        for (pos, &i) in cur.iter().enumerate() {
            let pr = &priors[offs[pos]..offs[pos + 1]];
            if self.games[i].poll(Some((pr, values[pos]))) == Poll::Need { next.push(i); }
        }
        self.active = next;
        self.fill();
    }

    pub fn finished(&self) -> bool { self.active.is_empty() && self.pending.is_empty() }

    pub fn take_result(&mut self, i: usize) -> Option<GameResult> { self.games[i].result.take() }
    pub fn n_games(&self) -> usize { self.games.len() }
    pub fn game_done(&self, i: usize) -> bool { self.games[i].done() }
}
