"""Chart for experiment 001. Reads runs/*.json, writes info_leak.png. Palette validated (blue #2a78d6, orange #eb6834)."""
import json, math, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def load(*names):  # pool several runs of the same matchup
    k = n = 0
    for nm in names:
        r = json.load(open(f"runs/{nm}.json")); n += r["games"]; k += round(r["win_rate_a"] * r["games"])
    lo, hi = wilson(k, n); return k / n, lo, hi, n

budgets = [50, 200, 800]
# vs Greedy: cheating UCT (true state) and honest UCT (5 sampled worlds, value aggregation)
vs_greedy_cheat  = [load("cheat50_vs_greedy"), load("n200_uct_vs_greedy"), load("n800_uct_vs_greedy")]
vs_greedy_honest = [load("n50_fair5v_vs_greedy"), load("n200_fair5v_vs_greedy"), load("n800_fair5v_vs_greedy")]
head2head = [load("n50_uct_vs_fair5v"), load("n200_uct_vs_fair5v_s1000", "n200_uct_vs_fair5v_s7000"), load("n800_uct_vs_fair5v_s3000")]

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.9), facecolor=SURF, gridspec_kw={"width_ratios": [1.25, 1]})

def draw(ax, rows, color, label, dx=0.0, marker="o"):
    xs = [i + dx for i in range(3)]
    ys = [r[0] for r in rows]
    ax.vlines(xs, [r[1] for r in rows], [r[2] for r in rows], color=color, lw=2, zorder=2)
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=9, mfc=color, mec=SURF, mew=2, label=label, zorder=3)
    return xs, ys

for ax in (a1, a2):
    ax.set_facecolor(SURF); ax.set_ylim(0.5, 1.08); ax.set_xlim(-0.4, 2.55)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{b}" for b in budgets]); ax.set_xlabel("simulations per decision (same for both bots)")
    ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_yticklabels([f"{int(v*100)}%" for v in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    ax.text(2.52, 0.508, "coin flip", ha="right", va="bottom", color=INK2, fontsize=9)

xs, ys = draw(a1, vs_greedy_cheat, ORANGE, "Cheating UCT (searches the true state)", dx=-0.04)
xh, yh = draw(a1, vs_greedy_honest, BLUE, "Honest UCT (guesses the hidden cards)", dx=0.04, marker="s")
a1.set_title("Win rate against the Greedy bot", loc="left", color=INK, fontsize=13, fontweight="bold")
a1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False, labelcolor=INK, fontsize=10)
for x, y in zip(xh, yh): a1.annotate(f"{y*100:.0f}%", (x, y), xytext=(13, -4), textcoords="offset points", ha="left", color=INK, fontsize=10)
for x, y in zip(xs, ys): a1.annotate(f"{y*100:.0f}%", (x, y), xytext=(0, 12), textcoords="offset points", ha="center", color=INK, fontsize=10)

x2, y2 = draw(a2, head2head, ORANGE, "Cheating UCT vs honest UCT")
a2.set_title("Cheater vs honest bot, head to head", loc="left", color=INK, fontsize=13, fontweight="bold")
for x, y, r in zip(x2, y2, head2head): a2.annotate(f"{y*100:.0f}%  (n={r[3]})", (x, y), xytext=(0, 13), textcoords="offset points", ha="center", color=INK, fontsize=10)
fig.text(0.01, 0.01, "Whiskers: 95% confidence interval (Wilson). Seat-balanced games to 40 points; Red7 1v1 Advanced rules. Experiment 001.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("info_leak.png", dpi=160, facecolor=SURF)
print({"cheat": vs_greedy_cheat, "honest": vs_greedy_honest, "h2h": head2head})
