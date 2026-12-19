#!/usr/bin/env python3
"""Play Red7 against a bot in your browser (clickable), full rules. Same engine, bots and logging as play.py.

  python scripts/play_web.py
  (opens http://localhost:8765 ; Ctrl-C in the terminal to stop)
  options: --bot <spec> (evaluation/full_play.py), --port 8765, --no-browser

Games are saved like play.py: games/*.json and games/results.jsonl (one line per finished
game; unfinished games are saved with "quit": true and not counted). Seats alternate between games.
"""
import argparse, datetime, json, os, random, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import r7core
import play as P                                   # shared: OUT, default_bot, RULES, NAMES, wilson

NUM = lambda c: c // 7 + 1
COL = lambda c: c % 7
CODE = lambda c: f"{NUM(c)}{'VIBGYOR'[COL(c)]}"


class Session:
    def __init__(self, spec):
        from evaluation.full_play import make_fbot
        self.spec = spec
        self.make_fbot = make_fbot
        self.lock = threading.Lock()
        self.new_game()

    # ------------------------------------------------------------------ game flow
    def new_game(self):
        os.makedirs(os.path.join(P.OUT, "games"), exist_ok=True)
        self.res_path = os.path.join(P.OUT, "results.jsonl")
        played = sum(1 for _ in open(self.res_path)) if os.path.exists(self.res_path) else 0
        self.me = played % 2
        self.seed = random.randrange(2 ** 31)
        self.bot = self.make_fbot(self.spec, self.seed)
        self.s = r7core.FGame.new_game(self.seed)
        self.rng = random.Random(self.seed)
        self.rnd = 1
        self.events = [f"Game {played + 1}: you are seat {self.me}. Round 1."]
        self.log = dict(bot=self.spec, seed=self.seed, human_seat=self.me, rules="full", ui="web",
                        started=datetime.datetime.now().isoformat(timespec="seconds"), moves=[], rounds=[])
        self.path = os.path.join(P.OUT, "games", f"{datetime.datetime.now():%Y%m%d-%H%M%S}-seed{self.seed}.json")
        self.recorded = False
        self.run_bot()

    def describe(self, a, who):
        s = self.s
        if a == 0: return f"{who} forfeit the round"
        if a < 50: return f"{who} played {CODE(a - 1)} to the palette"
        if a < 99:
            c = a - 50
            d = " and drew a card" if NUM(c) > len(s.palette(s.cur)) and s.deck_size > 0 else ""
            return f"{who} discarded {CODE(c)} to the canvas: rule {P.NAMES[COL(c)]}{d}"
        if a == 99: return f"{who} ended the turn"
        if a < 149: return f"{who} (7) moved palette {CODE(a - 100)} to the canvas: rule {P.NAMES[COL(a - 100)]}"
        if a < 198: return f"{who} (7) moved palette {CODE(a - 149)} to the top of the deck"
        if a < 247: return f"{who} (5) also played {CODE(a - 198)} to the palette"
        return f"{who} (1) put {'your' if who == 'Bot' else 'the bot' + chr(39) + 's'} palette {CODE(a - 247)} on top of the deck"

    def apply(self, a, who):
        self.events.append(self.describe(a, who))
        self.log["moves"].append(dict(round=self.rnd, player="human" if who == "You" else "bot", action=int(a)))
        self.s = self.s.step(a)
        if self.s.round_over:
            self.end_round()

    def run_bot(self):
        while not self.s.round_over and self.s.cur != self.me:
            self.apply(self.bot.act(self.s), "Bot")

    def end_round(self):
        s = self.s
        w = 0 if s.active[0] else 1
        self.events.append(f"Round {self.rnd} won by {'YOU' if w == self.me else 'the bot'} under "
                           f"{P.NAMES[s.rule]}. Score: you {s.scores[self.me]} - bot {s.scores[1 - self.me]}.")
        self.log["rounds"].append(dict(round=self.rnd, winner="human" if w == self.me else "bot", scores=list(s.scores)))
        if s.game_over and not self.recorded:
            won = s.game_winner == self.me
            self.log.update(finished=datetime.datetime.now().isoformat(timespec="seconds"), human_won=won,
                            scores=list(s.scores))
            json.dump(self.log, open(self.path, "w"), indent=1)
            with open(self.res_path, "a") as f:
                f.write(json.dumps(dict(bot=self.spec, seed=self.seed, human_seat=self.me, human_won=won,
                                        scores=list(s.scores), rounds=self.rnd, date=self.log["finished"],
                                        file=os.path.basename(self.path), ui="web")) + "\n")
            self.recorded = True
            self.events.append(f"GAME OVER: {'you win' if won else 'the bot wins'} {s.scores[self.me]} - {s.scores[1 - self.me]}.")
        else:
            json.dump(dict(self.log, quit=True), open(self.path, "w"), indent=1)   # autosave, not counted

    def next_round(self):
        if not self.s.round_over or self.s.game_over:
            return
        self.s = self.s.next_round(self.rng.randrange(1 << 62))
        self.rnd += 1
        self.events.append(f"Round {self.rnd}.")
        self.run_bot()

    # ------------------------------------------------------------------ view
    def record(self):
        if not os.path.exists(self.res_path):
            return dict(w=0, n=0)
        rows = [json.loads(l) for l in open(self.res_path)]
        rs = [r for r in rows if r["bot"] == self.spec]
        n, w = len(rs), sum(r["human_won"] for r in rs)
        lo, hi = P.wilson(w, n) if n else (0, 1)
        return dict(w=w, n=n, lo=round(lo * 100), hi=round(hi * 100))

    def actions(self):
        s, me = self.s, self.me
        if s.round_over or s.cur != me:
            return []
        out = []
        pal = len(s.palette(me)); opp = len(s.palette(1 - me))
        for a in s.legal():
            if a == 0: out.append(dict(a=a, kind="forfeit", label="Forfeit round"))
            elif a < 50:
                c = a - 1; n = NUM(c); note = ""
                if n == 7 and pal >= 1: note = "then move another palette card"
                elif n == 5 and len(s.hand(me)) > 1: note = "then play another card"
                elif n == 3 and s.deck_size > 0: note = "then draw a card"
                elif n == 1 and opp > 0 and opp >= pal + 1: note = "then take a bot palette card"
                out.append(dict(a=a, kind="pal", card=c, label="Play to palette", note=note))
            elif a < 99:
                c = a - 50
                draw = NUM(c) > pal and s.deck_size > 0
                out.append(dict(a=a, kind="can", card=c, label=f"Discard: rule {P.NAMES[COL(c)]}",
                                note="+ draw a card" if draw else ""))
            elif a == 99: out.append(dict(a=a, kind="end", label="End turn" if s.winning(me) else "End turn (you are losing: eliminated)"))
            elif a < 149: out.append(dict(a=a, kind="7c", card=a - 100, label=f"To canvas: rule {P.NAMES[COL(a - 100)]}"))
            elif a < 198: out.append(dict(a=a, kind="7d", card=a - 149, label="To top of deck"))
            elif a < 247: out.append(dict(a=a, kind="5", card=a - 198, label="Also play to palette"))
            else: out.append(dict(a=a, kind="1", card=a - 247, label="Put on top of deck"))
        return out

    def view(self):
        s, me = self.s, self.me
        opp = 1 - me
        ro = s.round_over
        return dict(
            me=me, round=self.rnd, scores=[s.scores[me], s.scores[opp]], rule=s.rule, rule_text=P.RULES[s.rule],
            canvas_top=s.canvas_top, deck=s.deck_size, known_top=s.known_top(), phase=s.phase,
            your_turn=(not ro and s.cur == me), winning=s.winning(me),
            hand=s.hand(me), my_pal=s.palette(me), bot_pal=s.palette(opp),
            my_q=s.qualifying(me), bot_q=s.qualifying(opp), bot_hand_n=len(s.hand(opp)),
            bot_hand=s.hand(opp) if ro else None, round_over=ro,
            round_winner=None if not ro else ("you" if (0 if s.active[0] else 1) == me else "bot"),
            game_over=s.game_over, you_won=(s.game_winner == me) if s.game_over else None,
            actions=self.actions(), events=self.events[-60:], bot=self.spec, record=self.record())


SESSION = None
HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Red7 vs bot</title>
<style>
:root{--bg:#f3f1ec;--panel:#fffdf8;--ink:#1d1b18;--muted:#6b665e;--line:#ddd7cc;--accent:#c4302b;--ok:#2e7d4f;--bad:#b3261e;
--R:#d4382f;--O:#ee8a1f;--Y:#e9c21f;--G:#3d9a4d;--B:#2d67cf;--I:#4a3e9e;--V:#8b3fa8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.wrap{display:grid;grid-template-columns:1fr 300px;gap:16px;max-width:1200px;margin:0 auto;padding:16px}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.top{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.score{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums}
.rule{padding:8px 14px;border-radius:999px;color:#fff;font-weight:700}
.rule.Y{color:#2b2400}
.badge{padding:4px 10px;border-radius:6px;font-weight:700;font-size:13px}
.win{background:#dff3e6;color:var(--ok)}.lose{background:#fbe1df;color:var(--bad)}
h3{margin:14px 0 6px;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.row{display:flex;gap:8px;flex-wrap:wrap;min-height:84px;align-items:flex-end}
.card{width:56px;height:80px;border-radius:8px;color:#fff;display:flex;flex-direction:column;justify-content:space-between;
padding:6px;font-weight:800;font-size:22px;box-shadow:0 1px 2px rgba(0,0,0,.15);position:relative;user-select:none;border:3px solid transparent}
.card small{font-size:10px;font-weight:600;opacity:.9}
.card.Y{color:#2b2400}
.card.count{border-color:#111;box-shadow:0 0 0 2px #fff inset}
.card.back{background:repeating-linear-gradient(45deg,#7a1f1b,#7a1f1b 6px,#a32a24 6px,#a32a24 12px)}
.card.click{cursor:pointer;transform:translateY(0);transition:transform .1s}
.card.click:hover{transform:translateY(-6px)}
.card.sel{transform:translateY(-10px);outline:3px solid #111;outline-offset:2px}
.card.dim{opacity:.45}
.canvas .card{width:70px;height:100px;font-size:28px}
.ref{width:70px;height:100px;border-radius:8px;border:2px dashed var(--R);display:flex;align-items:center;justify-content:center;
text-align:center;font-size:12px;color:var(--R);font-weight:700}
.actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
button{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer}
button:hover{border-color:#999}button.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
button.danger{color:var(--bad)}
.hint{color:var(--muted);margin-top:6px}
.log{font-size:13px;max-height:520px;overflow:auto}.log div{padding:3px 0;border-bottom:1px solid #eee8de}
.overlay{position:fixed;inset:0;background:rgba(20,18,15,.45);display:flex;align-items:center;justify-content:center;padding:16px}
.modal{background:var(--panel);border-radius:12px;padding:20px;max-width:520px;width:100%}
.muted{color:var(--muted)}
</style></head><body>
<div class="wrap"><div>
 <div class="panel top" id="top"></div>
 <div class="panel" style="margin-top:12px">
  <h3>Bot</h3><div class="row" id="botrow"></div>
  <h3>Bot palette</h3><div class="row" id="botpal"></div>
  <div style="display:flex;gap:28px;align-items:flex-end;margin:10px 0">
   <div class="canvas"><h3>Canvas</h3><div id="canvas"></div></div>
   <div><h3>Deck</h3><div id="deck" class="muted"></div></div>
  </div>
  <h3>Your palette</h3><div class="row" id="mypal"></div>
  <h3>Your hand</h3><div class="row" id="hand"></div>
  <div class="hint" id="hint"></div>
  <div class="actions" id="acts"></div>
 </div></div>
 <div class="panel"><h3>Record vs this bot</h3><div id="rec" class="muted"></div><h3>Rules</h3>
 <div class="muted" style="font-size:13px">Red highest card · Orange most of one number · Yellow most of one colour · Green most even ·
 Blue most different colours · Indigo longest run · Violet most below 4. Ties: highest counting card. Discard number &gt; your palette size: draw.
 Odd card to palette: 7 move another palette card (canvas/deck top) · 5 play another · 3 draw · 1 take a bot palette card (if it has ≥ yours).
 Bold border = counting card.</div><h3>Log</h3><div class="log" id="log"></div></div>
</div><div id="ov"></div>
<script>
const COLS="VIBGYOR",NAMES=["Violet","Indigo","Blue","Green","Yellow","Orange","Red"];
let S=null,sel=null;
const num=c=>Math.floor(c/7)+1,col=c=>c%7;
function card(c,{count=false,click=false,selc=false,dim=false}={}){const L=COLS[col(c)];
 return `<div class="card ${L} ${count?'count':''} ${click?'click':''} ${selc?'sel':''} ${dim?'dim':''}" data-c="${c}" style="background:var(--${L})">${num(c)}<small>${NAMES[col(c)]}</small></div>`}
async function api(p,b){const r=await fetch(p,{method:b?'POST':'GET',headers:{'Content-Type':'application/json'},body:b?JSON.stringify(b):undefined});S=await r.json();sel=null;render()}
function acts(kind){return S.actions.filter(a=>kind.includes(a.kind))}
function render(){const s=S,L=COLS[s.rule];
 document.getElementById('top').innerHTML=`<div class="score">You ${s.scores[0]} – ${s.scores[1]} Bot</div><div class="muted">to 40 · round ${s.round}</div>
 <div class="rule ${L}" style="background:var(--${L})">${s.rule_text}</div>
 <span class="badge ${s.winning?'win':'lose'}">${s.winning?'You are winning':'You are losing'}</span>`;
 const ph=s.phase, my=s.your_turn;
 document.getElementById('botrow').innerHTML=(s.bot_hand?s.bot_hand.map(c=>card(c)).join(''):Array(s.bot_hand_n).fill('<div class="card back"></div>').join(''))+`<span class="muted">${s.bot_hand?'bot hand (revealed)':s.bot_hand_n+' cards in hand'}</span>`;
 const take=my&&ph==3?acts(['1']).map(a=>a.card):[];
 document.getElementById('botpal').innerHTML=s.bot_pal.map(c=>card(c,{count:s.bot_q.includes(c),click:take.includes(c),selc:sel===c&&ph==3})).join('')||'<span class="muted">empty</span>';
 document.getElementById('canvas').innerHTML=s.canvas_top===null?'<div class="ref">Start card<br>Rule: Red</div>':card(s.canvas_top);
 document.getElementById('deck').innerHTML=`${s.deck} cards`+(s.known_top.length?`<div style="margin-top:6px">known on top:</div><div class="row" style="min-height:0">${s.known_top.map(c=>card(c)).join('')}</div>`:'');
 const sevens=my&&ph==1?acts(['7c','7d']).map(a=>a.card):[];
 document.getElementById('mypal').innerHTML=s.my_pal.map(c=>card(c,{count:s.my_q.includes(c),click:sevens.includes(c),selc:sel===c&&ph==1})).join('')||'<span class="muted">empty</span>';
 const handActs=my?S.actions.filter(a=>['pal','can','5'].includes(a.kind)).map(a=>a.card):[];
 document.getElementById('hand').innerHTML=s.hand.map(c=>card(c,{click:handActs.includes(c),dim:my&&!handActs.includes(c)&&ph!=1&&ph!=3,selc:sel===c&&(ph==0||ph==2||ph==4)})).join('');
 const hint={0:'Your turn: click a card in your hand.',1:'Your 7 acts: click another card in your palette.',2:'Your 5 acts: click a hand card to play it too.',3:'Your 1 acts: click a bot palette card.',4:'Optional: discard a hand card to the canvas, or end your turn.'}[ph];
 document.getElementById('hint').textContent=s.round_over?'':(my?hint:'Bot is thinking…');
 let html='';
 if(my&&sel!==null){S.actions.filter(a=>a.card===sel).forEach(a=>{html+=`<button class="primary" data-a="${a.a}">${a.label}${a.note?' · '+a.note:''}</button>`})}
 if(my){S.actions.filter(a=>a.kind==='end').forEach(a=>html+=`<button data-a="${a.a}">${a.label}</button>`);
        S.actions.filter(a=>a.kind==='forfeit').forEach(a=>html+=`<button class="danger" data-a="${a.a}">${a.label}</button>`)}
 document.getElementById('acts').innerHTML=html;
 const r=s.record;document.getElementById('rec').innerHTML=r.n?`${r.w} – ${r.n-r.w} (${Math.round(100*r.w/r.n)}%, 95%: ${r.lo}–${r.hi}%)<br><span style="font-size:12px">${s.bot}</span>`:`no finished games yet<br><span style="font-size:12px">${s.bot}</span>`;
 document.getElementById('log').innerHTML=s.events.slice().reverse().map(e=>`<div>${e}</div>`).join('');
 let ov='';
 if(s.round_over){ov=`<div class="overlay"><div class="modal"><h2 style="margin-top:0">${s.game_over?(s.you_won?'You win the game!':'The bot wins the game'):(s.round_winner==='you'?'You win the round':'The bot wins the round')}</h2>
 <p>Score: you ${s.scores[0]} – ${s.scores[1]} bot. Final rule: ${NAMES[s.rule]}.</p><p class="muted">Bot's hand was:</p><div class="row" style="min-height:0">${(s.bot_hand||[]).map(c=>card(c)).join('')||'<span class="muted">empty</span>'}</div>
 <div class="actions">${s.game_over?'<button class="primary" id="newg">New game</button>':'<button class="primary" id="nextr">Next round</button>'}<button id="peek">Look at the table</button></div></div></div>`}
 const o=document.getElementById('ov');o.innerHTML=ov;
 const nx=document.getElementById('nextr');if(nx)nx.onclick=()=>api('/api/next',{});
 const ng=document.getElementById('newg');if(ng)ng.onclick=()=>api('/api/new',{});
 const pk=document.getElementById('peek');if(pk)pk.onclick=()=>{o.innerHTML=`<div style="position:fixed;bottom:16px;right:16px"><button class="primary" id="back">${s.game_over?'New game':'Next round'}</button></div>`;
   document.getElementById('back').onclick=()=>api(s.game_over?'/api/new':'/api/next',{})};
}
document.addEventListener('click',e=>{const b=e.target.closest('button[data-a]');if(b){api('/api/move',{a:+b.dataset.a});return}
 const c=e.target.closest('.card.click');if(c){sel=+c.dataset.c;const only=S.actions.filter(a=>a.card===sel);
   if(only.length===1&&(only[0].kind==='5'||only[0].kind==='1')){api('/api/move',{a:only[0].a});return}render()}});
api('/api/state');
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            return self.send(200, HTML, "text/html; charset=utf-8")
        if self.path == "/api/state":
            with SESSION.lock: return self.send(200, json.dumps(SESSION.view()))
        self.send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        with SESSION.lock:
            s = SESSION
            if self.path == "/api/move":
                a = int(body.get("a", -1))
                if not s.s.round_over and s.s.cur == s.me and a in s.s.legal():
                    s.apply(a, "You")
                    s.run_bot()
            elif self.path == "/api/next":
                s.next_round()
            elif self.path == "/api/new":
                if not s.recorded:
                    json.dump(dict(s.log, quit=True), open(s.path, "w"), indent=1)
                s.new_game()
            return self.send(200, json.dumps(s.view()))


def main():
    global SESSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default=None); ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    spec = a.bot or P.default_bot()
    print(f"Loading bot {spec} ...")
    SESSION = Session(spec)
    url = f"http://localhost:{a.port}"
    print(f"Open {url}  (Ctrl-C to stop)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        HTTPServer(("127.0.0.1", a.port), H).serve_forever()
    except KeyboardInterrupt:
        if not SESSION.recorded:
            json.dump(dict(SESSION.log, quit=True), open(SESSION.path, "w"), indent=1)
        print("\nstopped")


if __name__ == "__main__":
    main()
