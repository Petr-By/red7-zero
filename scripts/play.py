#!/usr/bin/env python3
"""Play Red7 against a bot in the terminal, full rules (advanced + action rules).

  python scripts/play.py                       # one game vs the default bot (see DEFAULT_BOT / --bot)
  python scripts/play.py --bot rollout:3200:4  # any spec of evaluation/full_play.py
  python scripts/play.py --stats               # your record so far, per bot

Rules: 1v1, first to 40, advanced draw bonus, action rules (7, 5, 3, 1) ON. The bot never sees your hand or the
hidden deck (honest search). Every game is saved to games/ (seed + every move,
replayable) and one line per finished game is appended to games/results.jsonl.
Seats alternate between games automatically. Type the number of a move; 'h' = rules, 'q' = quit (saved, not counted).
"""
import argparse, datetime, glob, json, math, os, random, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import r7core

OUT = os.path.join(ROOT, "games")
CKPT = os.path.join("checkpoints", "c400.pt")
COLS = "VIBGYOR"                                  # colour index 0..6
NAMES = ["Violet", "Indigo", "Blue", "Green", "Yellow", "Orange", "Red"]
RULES = ["Violet: most cards below 4", "Indigo: most cards in a run (consecutive numbers)",
         "Blue: most different colours", "Green: most even cards", "Yellow: most cards of one colour",
         "Orange: most cards of one number", "Red: highest card"]
ANSI = ["35", "38;5;61", "34", "32", "33", "38;5;208", "31"]
PHASES = ["your turn", "action of your 7", "action of your 5", "action of your 1", "optional canvas discard"]
COLOUR = True


def default_bot():
    """The released network (checkpoints/c400.pt) with the noise-aware search at 1,600 simulations over 4 deals
    (about 0.2 s per move); without it, tree search with random playouts."""
    if os.path.exists(os.path.join(ROOT, CKPT)):
        return f"azgz-search:{CKPT}:1600:4:3"
    return "rollout:3200:4"


def num(c): return c // 7 + 1
def col(c): return c % 7


def card(c, mark=False):
    s = f"{num(c)}{COLS[col(c)]}"
    s = f"[{s}]" if mark else f" {s} "
    return f"\033[{ANSI[col(c)]};1m{s}\033[0m" if COLOUR else s


def cardlist(cs, marked=()):
    return " ".join(card(c, c in marked) for c in sorted(cs)) or "(empty)"


def rule_text(r):
    s = RULES[r]
    return f"\033[{ANSI[r]};1m{s}\033[0m" if COLOUR else s


def action_text(a, s, me):
    """Describe action index a in state s for player me."""
    pal = len(s.palette(me))
    if a == 0: return "forfeit the round (the opponent wins it)"
    if a < 50:
        c = a - 1
        act = {7: "  -> 7 acts: move another palette card", 5: "  -> 5 acts: play another card",
               3: "  -> 3 acts: draw a card", 1: "  -> 1 acts if they have >= your palette count"}.get(num(c), "")
        return f"palette {card(c)}{act}"
    if a < 99:
        c = a - 50
        draw = "  + draw a card" if num(c) > pal and s.deck_size > 0 else ""
        return f"canvas {card(c)} -> rule {NAMES[col(c)]}{draw}  (ends turn)"
    if a == 99: return "end turn" + ("" if s.winning(me) else "  (you are LOSING: eliminated)")
    if a < 149: c = a - 100; return f"7: move palette {card(c)} to the canvas -> rule {NAMES[col(c)]}"
    if a < 198: c = a - 149; return f"7: move palette {card(c)} to the top of the deck (public)"
    if a < 247: c = a - 198; return f"5: also play {card(c)} to your palette"
    c = a - 247; return f"1: put the bot's palette {card(c)} on top of the deck (public)"


def show(s, me):
    opp = 1 - me
    q = set(s.qualifying(me)) | set(s.qualifying(opp))
    print("\n" + "-" * 76)
    print(f"Score  you {s.scores[me]} - bot {s.scores[opp]}   (to 40)   deck {s.deck_size} cards" +
          (f"   known on top: {cardlist(s.known_top())}" if s.known_top() else ""))
    top = "reference card" if s.canvas_top is None else f"top card {card(s.canvas_top).strip()}"
    print(f"Rule   {rule_text(s.rule)}  ({top})")
    print(f"Bot    palette: {cardlist(s.palette(opp), q)}    hand: {len(s.hand(opp))} cards")
    print(f"You    palette: {cardlist(s.palette(me), q)}")
    print(f"       hand:    {cardlist(s.hand(me))}")
    print(f"       [x] = counting cards; you are {'WINNING' if s.winning(me) else 'LOSING'}  --  {PHASES[s.phase]}")


def ask(n):
    while True:
        x = input(f"Your move [1-{n}, h, q]: ").strip().lower()
        if x == "q": return None
        if x == "h":
            print("\n".join("  " + r for r in reversed(RULES)))
            print("  Ties: highest counting card (number, then colour R>O>Y>G>B>I>V). You must be winning at the end\n"
                  "  of your turn. Canvas discard: number > your palette size -> draw a card. Odd cards played to the\n"
                  "  palette act: 7 move another palette card to canvas/deck top, 5 play another card, 3 draw,\n"
                  "  1 put an opponent palette card on the deck (only if they have at least as many palette cards).")
            continue
        if x.isdigit() and 1 <= int(x) <= n: return int(x) - 1


def wilson(w, n, z=1.96):
    p = w / n; d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def stats():
    path = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(path):
        print("no finished games yet"); return
    rows = [json.loads(l) for l in open(path)]
    for bot in sorted({r["bot"] for r in rows}):
        rs = [r for r in rows if r["bot"] == bot]; n = len(rs); w = sum(r["human_won"] for r in rs)
        lo, hi = wilson(w, n)
        ys = sum(r["scores"][r["human_seat"]] for r in rs) / n; bs = sum(r["scores"][1 - r["human_seat"]] for r in rs) / n
        print(f"{bot}\n  you {w} - {n - w} bot = {w / n:.0%} [{lo:.0%}, {hi:.0%}]   average score you {ys:.1f}, bot {bs:.1f}")


def main():
    global COLOUR
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seat", type=int, choices=[0, 1], default=None)
    ap.add_argument("--no-colour", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    COLOUR = not a.no_colour
    if a.stats:
        stats(); return
    from evaluation.full_play import make_fbot
    spec = a.bot or default_bot()
    os.makedirs(os.path.join(OUT, "games"), exist_ok=True)
    res_path = os.path.join(OUT, "results.jsonl")
    played = sum(1 for _ in open(res_path)) if os.path.exists(res_path) else 0
    me = a.seat if a.seat is not None else played % 2
    seed = a.seed if a.seed is not None else random.randrange(2 ** 31)
    print(f"Loading bot {spec} ...")
    bot = make_fbot(spec, seed)
    print(f"Game {played + 1}: you are seat {me}, seed {seed}. Full rules (draw bonus + actions).")
    s = r7core.FGame.new_game(seed)
    rng = random.Random(seed)                                  # same round seeding as evaluation/full_play.play_fgame
    log = dict(bot=spec, seed=seed, human_seat=me, rules="full", started=datetime.datetime.now().isoformat(timespec="seconds"),
               moves=[], rounds=[])
    path = os.path.join(OUT, "games", f"{datetime.datetime.now():%Y%m%d-%H%M%S}-seed{seed}.json")
    rnd = 0
    try:
        while not s.game_over:
            rnd += 1
            print(f"\n==================== Round {rnd} ====================")
            while not s.round_over:
                legal = s.legal()
                if s.cur == me:
                    show(s, me)
                    for i, mv in enumerate(legal):
                        print(f"  {i + 1:2d}. {action_text(mv, s, me)}")
                    k = ask(len(legal))
                    if k is None:
                        log["quit"] = True; json.dump(log, open(path, "w"), indent=1)
                        print(f"Quit. Saved (not counted): {path}"); return
                    mv = legal[k]
                else:
                    t = time.time(); mv = bot.act(s)
                    print(f"  Bot: {action_text(mv, s, s.cur)}   ({time.time() - t:.1f}s)")
                log["moves"].append(dict(round=rnd, player="human" if s.cur == me else "bot", action=int(mv)))
                s = s.step(mv)
            w = 0 if s.active[0] else 1
            winner = "YOU" if w == me else "the bot"
            print(f"\n  Round {rnd} won by {winner} under {RULES[s.rule]}.")
            print(f"  Bot palette {cardlist(s.palette(1 - me))}   bot hand was {cardlist(s.hand(1 - me))}")
            print(f"  Your palette {cardlist(s.palette(me))}   score: you {s.scores[me]} - bot {s.scores[1 - me]}")
            log["rounds"].append(dict(round=rnd, winner="human" if w == me else "bot", scores=list(s.scores)))
            if not s.game_over:
                s = s.next_round(rng.randrange(1 << 62))
    except KeyboardInterrupt:
        log["quit"] = True; json.dump(log, open(path, "w"), indent=1)
        print(f"\nInterrupted. Saved (not counted): {path}"); return
    won = s.game_winner == me
    print(f"\n{'YOU WIN' if won else 'The bot wins'} {s.scores[me]} - {s.scores[1 - me]}.")
    log.update(finished=datetime.datetime.now().isoformat(timespec="seconds"), human_won=won, scores=list(s.scores))
    json.dump(log, open(path, "w"), indent=1)
    with open(res_path, "a") as f:
        f.write(json.dumps(dict(bot=spec, seed=seed, human_seat=me, human_won=won, scores=list(s.scores), rounds=rnd,
                                date=log["finished"], file=os.path.basename(path))) + "\n")
    print(f"Saved: {path}\n"); stats()


if __name__ == "__main__":
    main()
