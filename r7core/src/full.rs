//! Red 7, FULL advanced 1v1 rules (draw bonus + scoring + action rules), see
//! red7/docs/RULES_FULL.md. A turn is a short sequence of decisions by the same player ("phases"):
//!   MAIN    forfeit | palette(c) | canvas(c)                        (palette -> the card's action -> CANVAS)
//!   A7      after a 7 hits the palette: another palette card -> canvas (must win the new rule) | -> top of deck
//!   A5      after a 5: another hand card -> palette (its own action triggers in turn)
//!   A1      after a 1: an opponent palette card -> top of deck
//!   CANVAS  after the palette play and its actions: canvas(c) | end turn
//! A 3 draws a card automatically. At the end of the turn the mover must be winning, otherwise it is eliminated
//! and the opponent wins the round. Cards put on top of the deck by a 7 or a 1 are public until drawn.
//! The start card is a separate reference card (REF), not the Red 7 of the deck (fixes the old quirk L-010).
use crate::game::{col, num, qualifying, summary, Moves, NC};
use rand::seq::SliceRandom;
use rand::Rng;

pub const REF: u8 = 255;
pub const PH_MAIN: u8 = 0;
pub const PH_A7: u8 = 1;
pub const PH_A5: u8 = 2;
pub const PH_A1: u8 = 3;
pub const PH_CANVAS: u8 = 4;

// action indices (296)
pub const F_FORFEIT: u16 = 0;
#[inline] pub fn f_pal(c: u8) -> u16 { 1 + c as u16 }       // 1..49
#[inline] pub fn f_can(c: u8) -> u16 { 50 + c as u16 }      // 50..98
pub const F_END: u16 = 99;
#[inline] pub fn f_7c(c: u8) -> u16 { 100 + c as u16 }      // 100..148
#[inline] pub fn f_7d(c: u8) -> u16 { 149 + c as u16 }      // 149..197
#[inline] pub fn f_5(c: u8) -> u16 { 198 + c as u16 }       // 198..246
#[inline] pub fn f_1(c: u8) -> u16 { 247 + c as u16 }       // 247..295
pub const F_NA: usize = 296;
pub const F_OBS: usize = 458;
const DECK0: u8 = 49;                                        // deck stored at deck[DECK0..], room above for "put on top"

#[inline] fn bit(c: u8) -> u64 { 1u64 << c }
#[inline] fn beats(a: (u8, u8), b: (u8, u8)) -> bool { a.0 > 0 && (a.0 > b.0 || (a.0 == b.0 && a.1 > b.1)) }
/// Optional "round value" table (exp 044): the expected game result for the player with `a` points against `b`
/// points at the start of a round, a, b in 0..40 (index a * 40 + b). When set, a finished round that does not end the
/// game is valued by it (search terminal value and self-play round target) instead of tanh(score difference / 20),
/// so "the game is lost now" stays clearly worse than "6 more points behind". Stored per
/// process; used only by searches with Params.table and by self-play started while a table is set.
static ROUND_TABLE: std::sync::RwLock<Option<Vec<f32>>> = std::sync::RwLock::new(None);

pub fn set_round_table(t: Option<Vec<f32>>) { *ROUND_TABLE.write().unwrap() = t; }
pub fn round_table_set() -> bool { ROUND_TABLE.read().unwrap().is_some() }

/// Value of a finished round for the player with `a` points against `b` (game result if someone reached the target):
/// the round table if `use_table` and one is set, else tanh(score difference / 20).
pub fn round_value(a: i16, b: i16, target: i16, use_table: bool) -> f64 {
    if a >= target || b >= target { return if a > b { 1.0 } else if b > a { -1.0 } else { 0.0 }; }
    if !use_table { return ((a - b) as f64 / 20.0).tanh(); }
    if let Some(t) = ROUND_TABLE.read().unwrap().as_ref() {
        let (i, j) = (a.clamp(0, 39) as usize, b.clamp(0, 39) as usize);
        return t[i * 40 + j] as f64;
    }
    ((a - b) as f64 / 20.0).tanh()
}

fn cards(m: u64) -> impl Iterator<Item = u8> {
    let mut m = m;
    std::iter::from_fn(move || if m == 0 { None } else { let c = m.trailing_zeros() as u8; m &= m - 1; Some(c) })
}

#[derive(Clone, Copy, Debug)]
pub struct FRules {
    pub actions: bool,          // action rules on (full advanced: yes)
    pub target: i16,            // 40 for 2 players
    pub canvas_after7: bool,    // after a 7 moved a palette card to the canvas, may the player still discard from hand?
    pub draw_on_7canvas: bool,  // does the 7's palette->canvas discard trigger the draw bonus?
    pub one_needs_more: bool,   // 1: only if opponent palette count >= own count (own count includes the 1)
    pub give_up_mid_turn: bool,  // in the canvas step the player may end the turn while losing (= lose the round), also
                                 // when a discard could save him, unless a 1 or 7 action triggered this turn
                                 // (confirmed in play: "you can pass after playing 3")
    pub stay_after_action: bool, // after playing a 1 or a 7 the player must end the turn winning: only action choices
                                 // that can still win are legal (online rule text: "You have played a 1 or a 7: you have
                                 // to stay in the game. If you can't win this turn you have to undo.")
}

impl Default for FRules {
    fn default() -> Self { FRules { actions: true, target: 40, canvas_after7: true, draw_on_7canvas: false, one_needs_more: true, give_up_mid_turn: true, stay_after_action: true } }
}

#[derive(Clone, Copy)]
pub struct FState {
    pub hands: [u64; 2],
    pub pals: [u64; 2],
    pub piles: [u64; 2],
    pub canvas_top: u8,         // REF at round start
    pub canvas_set: u64,        // cards on the canvas this round
    pub deck: [u8; 2 * NC],     // deck[dpos..dlen], deck[dpos] is drawn next
    pub dpos: u8,
    pub dlen: u8,
    pub known: u8,              // deck[dpos..dpos+known] are public (put there by a 7 or a 1)
    pub pubh: [u64; 2],
    pub stay: bool,             // a 1 or 7 action triggered in this turn: the player must end it winning         // cards in each hand known to both players: drawn from the known deck top
                                // (2026-10-23: before this, a drawn known card was forgotten by every re-deal)
    pub active: [bool; 2],
    pub cur: u8,
    pub phase: u8,
    pub trig: u8,               // the 7 whose action is pending (it may not move itself)
    pub scores: [i16; 2],
    pub round_over: bool,
    pub game_over: bool,
    pub game_winner: i8,
    pub insufficient: bool,     // game ended because a new round could not be dealt
    pub rules: FRules,
}

impl FState {
    #[inline] pub fn rule(&self) -> u8 { if self.canvas_top == REF { 6 } else { col(self.canvas_top) } }
    #[inline] pub fn deck_size(&self) -> u8 { self.dlen - self.dpos }
    #[inline] pub fn terminal(&self) -> bool { self.round_over || self.game_over }
    #[inline] fn wins_under(&self, p: usize, pal: u64, rule: u8) -> bool { beats(summary(pal, rule), summary(self.pals[1 - p], rule)) }
    #[inline] pub fn winning(&self, p: usize) -> bool { self.wins_under(p, self.pals[p], self.rule()) }
    pub fn known_cards(&self) -> u64 {
        let mut m = 0u64;
        for i in 0..self.known { m |= bit(self.deck[(self.dpos + i) as usize]); }
        m
    }

    /// New game (prev = None) or next round. None = fewer than 16 cards left to deal.
    pub fn new_round<R: Rng>(prev: Option<&FState>, rules: FRules, rng: &mut R) -> Option<FState> {
        let (scores, piles) = match prev { Some(p) => (p.scores, p.piles), None => ([0, 0], [0, 0]) };
        let scored = piles[0] | piles[1];
        let mut deck: Vec<u8> = (0..NC as u8).filter(|&c| scored & bit(c) == 0).collect();
        if deck.len() < 16 { return None; }
        deck.shuffle(rng);
        let mut s = FState {
            hands: [0; 2], pals: [0; 2], piles, canvas_top: REF, canvas_set: 0, deck: [0; 2 * NC], dpos: DECK0,
            dlen: DECK0, known: 0, pubh: [0; 2], stay: false, active: [true, true], cur: 0, phase: PH_MAIN, trig: 0, scores, round_over: false,
            game_over: false, game_winner: -1, insufficient: false, rules,
        };
        for &c in &deck[0..7] { s.hands[0] |= bit(c); }
        for &c in &deck[7..14] { s.hands[1] |= bit(c); }
        s.pals[0] = bit(deck[14]); s.pals[1] = bit(deck[15]);
        let rest = &deck[16..];
        s.deck[DECK0 as usize..DECK0 as usize + rest.len()].copy_from_slice(rest);
        s.dlen = DECK0 + rest.len() as u8;
        s.cur = if deck[14] > deck[15] { 1 } else { 0 };     // the player NOT winning at Red starts
        Some(s)
    }

    /// Next round, or the end of the game on points when no round can be dealt.
    pub fn next_round<R: Rng>(&self, rng: &mut R) -> FState {
        match FState::new_round(Some(self), self.rules, rng) {
            Some(s) => s,
            None => {
                let mut s = *self;
                s.game_over = true; s.insufficient = true;
                s.game_winner = if s.scores[0] > s.scores[1] { 0 } else if s.scores[1] > s.scores[0] { 1 } else { -1 };
                s
            }
        }
    }

    fn draw(&mut self, p: usize) {
        if self.dpos < self.dlen {
            let c = self.deck[self.dpos as usize];
            self.hands[p] |= bit(c);
            self.dpos += 1;
            if self.known > 0 { self.known -= 1; self.pubh[p] |= bit(c); }
        }
    }

    fn put_top(&mut self, c: u8) {
        self.dpos -= 1;
        self.deck[self.dpos as usize] = c;
        self.known += 1;
    }

    fn end_round(&mut self, w: usize) {
        let scored = qualifying(self.pals[w], self.rule());
        let mut pts = 0i16;
        for c in cards(scored) { pts += num(c) as i16; }
        self.scores[w] += pts;
        self.piles[w] |= scored;
        self.pals[w] &= !scored;
        self.round_over = true;
        if self.scores[w] >= self.rules.target { self.game_over = true; self.game_winner = w as i8; }
    }

    fn eliminate(&mut self, p: usize) { self.active[p] = false; self.end_round(1 - p); }

    fn end_turn(&mut self) {
        let p = self.cur as usize;
        if !self.winning(p) { self.eliminate(p); return; }
        self.cur = 1 - self.cur;
        self.phase = PH_MAIN;
        self.stay = false;
    }

    fn one_allowed(&self, p: usize) -> bool {
        let opp = self.pals[1 - p].count_ones();
        opp > 0 && (!self.rules.one_needs_more || opp >= self.pals[p].count_ones())
    }

    /// The card `c` has just been put on the mover's palette: start its action, or go to the canvas phase.
    fn resolve(&mut self, c: u8) {
        let p = self.cur as usize;
        self.phase = PH_CANVAS;
        if !self.rules.actions { return; }
        match num(c) {
            7 => if self.pals[p] & !bit(c) != 0 { self.phase = PH_A7; self.trig = c; self.stay = true; },
            5 => if self.hands[p] != 0 { self.phase = PH_A5; },
            3 => self.draw(p),
            1 => if self.one_allowed(p) { self.phase = PH_A1; self.stay = true; },
            _ => {}
        }
    }

    fn discard_from_hand(&mut self, c: u8) {
        let p = self.cur as usize;
        self.hands[p] &= !bit(c);
        self.canvas_top = c;
        self.canvas_set |= bit(c);
        if num(c) as u32 > self.pals[p].count_ones() { self.draw(p); }
    }

    // ------------------------------------------------------------------ legality

    fn canvas_ok(&self, p: usize, c: u8) -> bool { self.wins_under(p, self.pals[p], col(c)) }
    /// A 7 may move palette card q to the canvas if the player can still end the turn winning: winning under the new
    /// rule at once, or (canvas_after7) by a hand discard to the canvas afterwards (confirmed in play:
    /// the move itself does not have to leave the player winning).
    fn seven_canvas_ok(&self, p: usize, q: u8) -> bool {
        if self.wins_under(p, self.pals[p] & !bit(q), col(q)) { return true; }
        if !self.rules.canvas_after7 { return false; }
        let mut s = *self; s.step_mut(f_7c(q)); s.viable()
    }

    /// Can the mover, in the current phase, still finish the turn winning? Draws (a 3) count as "maybe" (true):
    /// legality must not depend on the hidden order of the deck.
    fn viable(&self) -> bool {
        let p = self.cur as usize;
        match self.phase {
            PH_CANVAS => self.winning(p) || cards(self.hands[p]).any(|c| self.canvas_ok(p, c)),
            PH_A7 => cards(self.pals[p] & !bit(self.trig)).any(|q| {
                if self.seven_canvas_ok(p, q) { return true; }
                let mut s = *self; s.step_mut(f_7d(q)); s.viable()
            }),
            PH_A5 => cards(self.hands[p]).any(|c| {
                if self.rules.actions && num(c) == 3 && self.deck_size() > 0 { return true; }
                let mut s = *self; s.step_mut(f_5(c)); s.viable()
            }),
            PH_A1 => cards(self.pals[1 - p]).any(|c| { let mut s = *self; s.step_mut(f_1(c)); s.viable() }),
            _ => true,
        }
    }

    fn palette_viable(&self, c: u8) -> bool {
        if self.rules.actions && num(c) == 3 && self.deck_size() > 0 { return true; }
        let mut s = *self; s.step_mut(f_pal(c)); s.viable()
    }

    pub fn legal(&self) -> Moves {
        let mut mv = Moves { n: 0, a: [0; 64] };
        let mut push = |a: u16, mv: &mut Moves| { mv.a[mv.n] = a; mv.n += 1; };
        let p = self.cur as usize;
        match self.phase {
            PH_MAIN => {
                if self.hands[p] == 0 { push(F_FORFEIT, &mut mv); return mv; }
                for c in cards(self.hands[p]) { if self.palette_viable(c) { push(f_pal(c), &mut mv); } }
                for c in cards(self.hands[p]) { if self.canvas_ok(p, c) { push(f_can(c), &mut mv); } }
                push(F_FORFEIT, &mut mv);
            }
            PH_A7 => {
                for q in cards(self.pals[p] & !bit(self.trig)) {
                    if self.seven_canvas_ok(p, q) { push(f_7c(q), &mut mv); }
                }
                let n0 = mv.n;
                for q in cards(self.pals[p] & !bit(self.trig)) {
                    if !self.rules.stay_after_action || { let mut s = *self; s.step_mut(f_7d(q)); s.viable() } {
                        push(f_7d(q), &mut mv);
                    }
                }
                if mv.n == 0 && n0 == 0 {      // no choice keeps the player in (reached via a 5's extra card): all lose
                    for q in cards(self.pals[p] & !bit(self.trig)) { push(f_7d(q), &mut mv); }
                }
            }
            PH_A5 => for c in cards(self.hands[p]) { push(f_5(c), &mut mv); },
            PH_A1 => {
                for c in cards(self.pals[1 - p]) {
                    if !self.rules.stay_after_action || { let mut s = *self; s.step_mut(f_1(c)); s.viable() } {
                        push(f_1(c), &mut mv);
                    }
                }
                if mv.n == 0 {                 // no choice keeps the player in (reached via a 5's extra card): all lose
                    for c in cards(self.pals[1 - p]) { push(f_1(c), &mut mv); }
                }
            }
            _ => {   // CANVAS
                for c in cards(self.hands[p]) { if self.canvas_ok(p, c) { push(f_can(c), &mut mv); } }
                // ending the turn while losing = giving up the round: always allowed (give_up_mid_turn), except after
                // a 1 or 7 action this turn (stay_after_action); otherwise only when nothing else is possible
                let give_up = self.rules.give_up_mid_turn && !(self.rules.stay_after_action && self.stay);
                if self.winning(p) || mv.n == 0 || give_up { push(F_END, &mut mv); }
            }
        }
        mv
    }

    pub fn step(&self, a: u16) -> FState { let mut s = *self; s.step_mut(a); s }

    pub fn step_mut(&mut self, a: u16) {
        let p = self.cur as usize;
        match a {
            0 => self.eliminate(p),
            1..=49 => { let c = (a - 1) as u8; self.hands[p] &= !bit(c); self.pals[p] |= bit(c); self.resolve(c); }
            50..=98 => { let c = (a - 50) as u8; self.discard_from_hand(c); self.end_turn(); }
            99 => self.end_turn(),
            100..=148 => {
                let c = (a - 100) as u8;
                self.pals[p] &= !bit(c); self.canvas_top = c; self.canvas_set |= bit(c);
                if self.rules.draw_on_7canvas && num(c) as u32 > self.pals[p].count_ones() { self.draw(p); }
                if self.rules.canvas_after7 { self.phase = PH_CANVAS; } else { self.end_turn(); }
            }
            149..=197 => { let c = (a - 149) as u8; self.pals[p] &= !bit(c); self.put_top(c); self.phase = PH_CANVAS; }
            198..=246 => { let c = (a - 198) as u8; self.hands[p] &= !bit(c); self.pals[p] |= bit(c); self.resolve(c); }
            247..=295 => { let c = (a - 247) as u8; self.pals[1 - p] &= !bit(c); self.put_top(c); self.phase = PH_CANVAS; }
            _ => panic!("bad action {a}"),
        }
        self.pubh[0] &= self.hands[0];          // a known card stops being "in hand" once it is played
        self.pubh[1] &= self.hands[1];
    }

    // ------------------------------------------------------------------ observation and hidden information

    /// 409 numbers from `pov`'s side: 0-207 as the old encoder (hand, own palette, opponent palette, canvas top,
    /// rule, scores/40, hand sizes/7, deck size/49), 208-212 phase, 213-261 the known next card of the deck,
    /// 262-310 other known deck cards, 311-359 canvas cards of this round under the top card, 360-408 cards in
    /// both score piles (both blocks: out of play, public), 409-457 cards known to be in the opponent's hand (drawn from
    /// the public deck top, exp 042). Canvas top is all zero while the reference card is
    /// showing. Networks trained on 311 inputs read the first 311 (same meaning).
    pub fn obs(&self, pov: usize, out: &mut [f32]) {
        for v in out.iter_mut() { *v = 0.0; }
        let opp = 1 - pov;
        let mut put = |off: usize, m: u64| for c in cards(m) { out[off + c as usize] = 1.0; };
        put(0, self.hands[pov]);
        put(49, self.pals[pov]);
        put(98, self.pals[opp]);
        if self.canvas_top != REF { put(147, bit(self.canvas_top)); }
        let mut rest = 0u64;
        for i in 1..self.known { rest |= bit(self.deck[(self.dpos + i) as usize]); }
        put(262, rest);
        if self.known > 0 { put(213, bit(self.deck[self.dpos as usize])); }
        let under = if self.canvas_top != REF { self.canvas_set & !bit(self.canvas_top) } else { self.canvas_set };
        put(311, under);
        put(360, self.piles[0] | self.piles[1]);
        put(409, self.pubh[opp] & self.hands[opp]);     // cards the opponent is known to hold (exp 042)
        out[196 + self.rule() as usize] = 1.0;
        out[203] = self.scores[pov] as f32 / 40.0;
        out[204] = self.scores[opp] as f32 / 40.0;
        out[205] = self.hands[pov].count_ones() as f32 / 7.0;
        out[206] = self.hands[opp].count_ones() as f32 / 7.0;
        out[207] = self.deck_size() as f32 / 49.0;
        out[208 + self.phase as usize] = 1.0;
    }

    /// Re-deal everything the mover cannot see: the opponent's hand (except the cards of it known to both, pubh)
    /// and the unknown part of the deck.
    pub fn determinize<R: Rng>(&self, rng: &mut R) -> FState { self.determinize_peek(rng, 0) }

    /// exp 068 (measurement only): as determinize, but the opponent's cards whose ids are in `peek` are also treated
    /// as known to the mover (always dealt to the opponent). pubh is NOT changed, so the network input still shows
    /// only what is really public. peek = 0 is exactly determinize (same cards, same random numbers).
    pub fn determinize_peek<R: Rng>(&self, rng: &mut R, peek: u64) -> FState {
        let me = self.cur as usize; let opp = 1 - me;
        let opp_known = (self.pubh[opp] | peek) & self.hands[opp];
        let known = self.hands[me] | self.pals[0] | self.pals[1] | self.canvas_set | self.piles[0] | self.piles[1]
            | self.known_cards() | opp_known;
        let mut pool: Vec<u8> = (0..NC as u8).filter(|&c| known & bit(c) == 0).collect();
        pool.shuffle(rng);
        let k = (self.hands[opp].count_ones() as usize - opp_known.count_ones() as usize).min(pool.len());
        let mut w = *self;
        w.hands[opp] = opp_known;
        for &c in &pool[..k] { w.hands[opp] |= bit(c); }
        let start = (self.dpos + self.known) as usize;
        let rest = &pool[k..];
        w.deck[start..start + rest.len()].copy_from_slice(rest);
        w.dlen = (start + rest.len()) as u8;
        w
    }

    /// Terminal value from player 0's side (game result, else tanh of the score difference / 20).
    pub fn value0(&self) -> f64 {
        if self.game_over { if self.game_winner == 0 { 1.0 } else if self.game_winner == 1 { -1.0 } else { 0.0 } }
        else { round_value(self.scores[0], self.scores[1], self.rules.target, false) }
    }
    /// Giving up in the canvas step while losing (L-062): the network prior of this move is not trustworthy.
    pub fn untrusted_move(&self) -> Option<u16> {
        if self.phase == PH_CANVAS && !self.round_over && !self.winning(self.cur as usize) { Some(F_END) } else { None }
    }
    /// Same, with the round table (if set) for a finished round that does not end the game (exp 044).
    pub fn value0_table(&self) -> f64 {
        if self.game_over { self.value0() } else { round_value(self.scores[0], self.scores[1], self.rules.target, true) }
    }

    /// Every card is in exactly one place (tests).
    pub fn check_cards(&self) -> Result<(), String> {
        let mut seen = 0u64;
        let mut add = |m: u64, what: &str| -> Result<(), String> {
            if seen & m != 0 { return Err(format!("card twice ({what})")); } seen |= m; Ok(())
        };
        add(self.hands[0], "hand0")?; add(self.hands[1], "hand1")?; add(self.pals[0], "pal0")?; add(self.pals[1], "pal1")?;
        add(self.piles[0], "pile0")?; add(self.piles[1], "pile1")?; add(self.canvas_set, "canvas")?;
        let mut d = 0u64;
        for i in self.dpos..self.dlen { d |= bit(self.deck[i as usize]); }
        if d.count_ones() as u8 != self.dlen - self.dpos { return Err("duplicate in deck".into()); }
        add(d, "deck")?;
        if seen != (1u64 << NC) - 1 { return Err(format!("missing cards: {:b}", !seen & ((1u64 << NC) - 1))); }
        Ok(())
    }
}
