//! Red 7 rules, actions and state on bitmasks. Mirrors game/rules.py, game/actions.py, game/engine.py
//! (advanced variant without the action rules) exactly; tests/test_r7core.py checks it against the Python code.
//!
//! Card id = (number-1)*7 + color  (0..48, same as neural/encoder.card_index). Id order == Card order
//! (number first, then color), so "highest card" is simply the highest id / highest set bit.
use rand::seq::SliceRandom;
use rand::Rng;

pub const NC: usize = 49;
pub const RED: u8 = 6;
pub const REF_CARD: u8 = 48; // "You Are Playing Red" reference card, stored as Red 7

#[inline]
pub fn num(c: u8) -> u8 { c / 7 + 1 }
#[inline]
pub fn col(c: u8) -> u8 { c % 7 }
#[inline]
fn bit(c: u8) -> u64 { 1u64 << c }
#[inline]
fn top(m: u64) -> u8 { 63 - m.leading_zeros() as u8 } // highest set bit (m != 0)

const fn num_mask(n: u8) -> u64 { 0x7Fu64 << ((n as u64 - 1) * 7) }
fn col_mask(c: u8) -> u64 { let mut m = 0u64; for n in 0..7 { m |= 1u64 << (n * 7 + c as u64); } m }
fn even_mask() -> u64 { num_mask(2) | num_mask(4) | num_mask(6) }
fn low_mask() -> u64 { num_mask(1) | num_mask(2) | num_mask(3) }

pub struct Tables { colm: [u64; 7], even: u64, low: u64 }
pub fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut colm = [0u64; 7];
        for c in 0..7 { colm[c] = col_mask(c as u8); }
        Tables { colm, even: even_mask(), low: low_mask() }
    })
}

/// (count of qualifying cards, id of the highest qualifying card) for a palette under a rule; (0,0) = none.
pub fn summary(pal: u64, rule: u8) -> (u8, u8) {
    if pal == 0 { return (0, 0); }
    let t = tables();
    match rule {
        6 => (1, top(pal)),
        5 => { // ORANGE: most cards of one number, tie -> higher number
            let (mut mc, mut bn) = (0u8, 0u8);
            for n in 1..=7u8 {
                let c = (pal & num_mask(n)).count_ones() as u8;
                if c > 0 && c >= mc { mc = c; bn = n; }
            }
            (mc, top(pal & num_mask(bn)))
        }
        4 => { // YELLOW: most cards of one color, tie -> color with the highest card
            let (mut mc, mut best) = (0u8, 0u8);
            for c in 0..7usize {
                let m = pal & t.colm[c];
                if m == 0 { continue; }
                let n = m.count_ones() as u8;
                let tp = top(m);
                if n > mc || (n == mc && tp > best) { mc = n; best = tp; }
            }
            (mc, best)
        }
        3 => { let q = pal & t.even; if q == 0 { (0, 0) } else { (q.count_ones() as u8, top(q)) } }
        0 => { let q = pal & t.low; if q == 0 { (0, 0) } else { (q.count_ones() as u8, top(q)) } }
        2 => { // BLUE: highest card of each color; count = colors present
            let mut n = 0u8;
            for c in 0..7usize { if pal & t.colm[c] != 0 { n += 1; } }
            (n, top(pal))
        }
        1 => { // INDIGO: longest run of consecutive numbers (best card per number), tie -> higher top card
            let (mut run_start, mut best_len, mut best_top) = (0u8, 0u8, 0u8);
            let mut prev = 0u8;
            let mut first = true;
            for n in 1..=7u8 {
                let m = pal & num_mask(n);
                if m == 0 { continue; }
                if first { run_start = n; first = false; } else if n != prev + 1 { run_start = n; }
                prev = n;
                let ln = n - run_start + 1;
                let tp = top(m);
                if ln > best_len || (ln == best_len && tp > best_top) { best_len = ln; best_top = tp; }
            }
            (best_len, best_top)
        }
        _ => unreachable!(),
    }
}

/// The qualifying cards themselves (for scoring at the end of a round).
pub fn qualifying(pal: u64, rule: u8) -> u64 {
    if pal == 0 { return 0; }
    let t = tables();
    match rule {
        6 => bit(top(pal)),
        5 => {
            let (mut mc, mut bn) = (0u8, 0u8);
            for n in 1..=7u8 {
                let c = (pal & num_mask(n)).count_ones() as u8;
                if c > 0 && c >= mc { mc = c; bn = n; }
            }
            pal & num_mask(bn)
        }
        4 => {
            let (mut mc, mut best, mut bc) = (0u8, 0u8, 0usize);
            for c in 0..7usize {
                let m = pal & t.colm[c];
                if m == 0 { continue; }
                let n = m.count_ones() as u8;
                let tp = top(m);
                if n > mc || (n == mc && tp > best) { mc = n; best = tp; bc = c; }
            }
            pal & t.colm[bc]
        }
        3 => pal & t.even,
        0 => pal & t.low,
        2 => { let mut q = 0u64; for c in 0..7usize { let m = pal & t.colm[c]; if m != 0 { q |= bit(top(m)); } } q }
        1 => {
            // best card per number; runs of consecutive numbers; pick the longest, tie -> highest top card
            let mut best_len = 0u8;
            let mut best_top = 0u8;
            let mut best_set = 0u64;
            let mut cur_set = 0u64;
            let mut cur_len = 0u8;
            let mut prev = 0u8;
            for n in 1..=7u8 {
                let m = pal & num_mask(n);
                if m == 0 { continue; }
                if cur_len > 0 && n == prev + 1 { cur_len += 1; cur_set |= bit(top(m)); }
                else { cur_len = 1; cur_set = bit(top(m)); }
                prev = n;
                let tp = top(m);
                if cur_len > best_len || (cur_len == best_len && tp > best_top) { best_len = cur_len; best_top = tp; best_set = cur_set; }
            }
            best_set
        }
        _ => unreachable!(),
    }
}

#[inline]
fn beats(a: (u8, u8), b: (u8, u8)) -> bool { a.0 > 0 && (a.0 > b.0 || (a.0 == b.0 && a.1 > b.1)) }

// ------------------------------------------------------------------------------------------------ actions
// idx 0 = forfeit; 1 + card = palette; 50 + card = canvas; 99 + p*49 + c = palette then canvas

pub const FORFEIT: u16 = 0;
#[inline]
pub fn a_palette(c: u8) -> u16 { 1 + c as u16 }
#[inline]
pub fn a_canvas(c: u8) -> u16 { 50 + c as u16 }
#[inline]
pub fn a_both(p: u8, c: u8) -> u16 { 99 + p as u16 * 49 + c as u16 }

pub struct Moves { pub n: usize, pub a: [u16; 64] }

/// Legal actions of the mover given only its hand, both palettes and the current rule (same order as
/// game/actions.py: palette moves, canvas moves, palette+canvas moves, forfeit).
pub fn legal_moves(hand: u64, my: u64, opp: u64, rule: u8) -> Moves {
    let mut mv = Moves { n: 0, a: [0; 64] };
    if hand == 0 { mv.a[0] = FORFEIT; mv.n = 1; return mv; }
    let mut osum: [Option<(u8, u8)>; 7] = [None; 7];
    let mut opp_s = |r: u8| -> (u8, u8) {
        if let Some(v) = osum[r as usize] { v } else { let v = summary(opp, r); osum[r as usize] = Some(v); v }
    };
    let mut cards = [0u8; 8]; let mut nc = 0;
    let mut m = hand; while m != 0 { cards[nc] = m.trailing_zeros() as u8; nc += 1; m &= m - 1; }
    let o = opp_s(rule);
    for i in 0..nc { let c = cards[i]; if beats(summary(my | bit(c), rule), o) { mv.a[mv.n] = a_palette(c); mv.n += 1; } }
    for i in 0..nc { let c = cards[i]; let r = col(c); if beats(summary(my, r), opp_s(r)) { mv.a[mv.n] = a_canvas(c); mv.n += 1; } }
    for i in 0..nc {
        let p = cards[i];
        let newp = my | bit(p);
        let mut won: [i8; 7] = [-1; 7];
        for j in 0..nc {
            if j == i { continue; }
            let c = cards[j]; let r = col(c) as usize;
            if won[r] < 0 { won[r] = beats(summary(newp, r as u8), opp_s(r as u8)) as i8; }
            if won[r] == 1 { mv.a[mv.n] = a_both(p, c); mv.n += 1; }
        }
    }
    mv.a[mv.n] = FORFEIT; mv.n += 1;
    mv
}

// ------------------------------------------------------------------------------------------------ state

#[derive(Clone, Copy)]
pub struct State {
    pub hands: [u64; 2],
    pub pals: [u64; 2],
    pub piles: [u64; 2],         // score piles
    pub canvas_top: u8,           // current rule card
    pub canvas_set: u64,          // cards played onto the canvas (not the reference card)
    pub deck: [u8; NC],           // draw deck, deck[deck_pos] is drawn next
    pub deck_len: u8,
    pub deck_pos: u8,
    pub active: [bool; 2],
    pub cur: u8,
    pub scores: [i16; 2],
    pub round_over: bool,
    pub game_over: bool,
    pub game_winner: i8,          // -1 = none
}

impl State {
    #[inline] pub fn rule(&self) -> u8 { col(self.canvas_top) }
    #[inline] pub fn deck_size(&self) -> u8 { self.deck_len - self.deck_pos }
    #[inline] pub fn terminal(&self) -> bool { self.round_over || self.game_over }

    pub fn legal(&self) -> Moves {
        let cp = self.cur as usize;
        legal_moves(self.hands[cp], self.pals[cp], self.pals[1 - cp], self.rule())
    }

    fn draw_bonus(&mut self, card: u8) {
        let cp = self.cur as usize;
        if num(card) as u32 > self.pals[cp].count_ones() && self.deck_pos < self.deck_len {
            self.hands[cp] |= bit(self.deck[self.deck_pos as usize]);
            self.deck_pos += 1;
        }
    }

    fn end_round(&mut self, winner: usize) {
        let rule = self.rule();
        let scored = qualifying(self.pals[winner], rule);
        let mut pts = 0i16; let mut m = scored;
        while m != 0 { pts += num(m.trailing_zeros() as u8) as i16; m &= m - 1; }
        self.scores[winner] += pts;
        self.piles[winner] |= scored;
        self.pals[winner] &= !scored;
        self.round_over = true;
        if self.scores[winner] >= 40 { self.game_over = true; self.game_winner = winner as i8; }
    }

    fn check_round_over(&mut self) {
        let a0 = self.active[0]; let a1 = self.active[1];
        if a0 && !a1 { self.end_round(0); }
        else if a1 && !a0 { self.end_round(1); }
        else if !a0 && !a1 { let w = self.cur as usize; self.end_round(w); }
    }

    /// Apply a legal action (engine.step without the optional action rules).
    pub fn step(&self, a: u16) -> State {
        let mut s = *self;
        let cp = s.cur as usize;
        if a == FORFEIT || s.hands[cp] == 0 {
            s.active[cp] = false;
            s.check_round_over();
            return s;
        }
        let (pal_card, canvas_card): (Option<u8>, Option<u8>) = if a < 50 { (Some((a - 1) as u8), None) }
            else if a < 99 { (None, Some((a - 50) as u8)) }
            else { let o = (a - 99) as u32; (Some((o / 49) as u8), Some((o % 49) as u8)) };
        if let Some(p) = pal_card { s.hands[cp] &= !bit(p); s.pals[cp] |= bit(p); }
        if let Some(c) = canvas_card {
            s.hands[cp] &= !bit(c);
            s.canvas_top = c;
            s.canvas_set |= bit(c);
            s.draw_bonus(c);
        }
        s.check_round_over();
        if !s.round_over { s.cur = 1 - s.cur; }
        s
    }

    /// 208-dim observation from `pov`'s side (neural/encoder.encode_state).
    pub fn obs(&self, pov: usize, out: &mut [f32]) {
        for v in out.iter_mut() { *v = 0.0; }
        let opp = 1 - pov;
        let mut put = |off: usize, m: u64| { let mut m = m; while m != 0 { out[off + m.trailing_zeros() as usize] = 1.0; m &= m - 1; } };
        put(0, self.hands[pov]);
        put(49, self.pals[pov]);
        put(98, self.pals[opp]);
        put(147, bit(self.canvas_top));
        out[196 + self.rule() as usize] = 1.0;
        out[203] = self.scores[pov] as f32 / 40.0;
        out[204] = self.scores[opp] as f32 / 40.0;
        out[205] = self.hands[pov].count_ones() as f32 / 7.0;
        out[206] = self.hands[opp].count_ones() as f32 / 7.0;
        out[207] = self.deck_size() as f32 / 49.0;
    }

    /// Re-deal everything the mover cannot see (evaluation/uct_bots.determinize).
    pub fn determinize<R: Rng>(&self, rng: &mut R) -> State {
        let me = self.cur as usize; let opp = 1 - me;
        let known = self.hands[me] | self.pals[0] | self.pals[1] | self.canvas_set | self.piles[0] | self.piles[1];
        let mut pool: Vec<u8> = (0..NC as u8).filter(|&c| known & bit(c) == 0).collect();
        let k = (self.hands[opp].count_ones() as usize).min(pool.len());
        pool.shuffle(rng);
        let mut w = *self;
        w.hands[opp] = 0;
        for &c in &pool[..k] { w.hands[opp] |= bit(c); }
        let rest = &pool[k..];
        w.deck_len = rest.len() as u8; w.deck_pos = 0;
        w.deck[..rest.len()].copy_from_slice(rest);
        w
    }
}

/// Start a round. `prev` carries scores and score piles (None = new game).
pub fn new_round<R: Rng>(prev: Option<&State>, rng: &mut R) -> Option<State> {
    let (scores, piles) = match prev { Some(p) => (p.scores, p.piles), None => ([0, 0], [0, 0]) };
    let scored = piles[0] | piles[1];
    let mut deck: Vec<u8> = (0..NC as u8).filter(|&c| scored & bit(c) == 0).collect();
    if deck.len() < 16 { return None; }
    deck.shuffle(rng);
    let mut s = State {
        hands: [0; 2], pals: [0; 2], piles, canvas_top: REF_CARD, canvas_set: 0,
        deck: [0; NC], deck_len: 0, deck_pos: 0, active: [true, true], cur: 0, scores,
        round_over: false, game_over: false, game_winner: -1,
    };
    for &c in &deck[0..7] { s.hands[0] |= bit(c); }
    for &c in &deck[7..14] { s.hands[1] |= bit(c); }
    s.pals[0] = bit(deck[14]); s.pals[1] = bit(deck[15]);
    let rest = &deck[16..];
    s.deck_len = rest.len() as u8;
    s.deck[..rest.len()].copy_from_slice(rest);
    s.cur = if deck[14] > deck[15] { 1 } else { 0 };
    Some(s)
}
