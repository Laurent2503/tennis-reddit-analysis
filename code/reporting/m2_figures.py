"""Figures for the milestone 2 pages (NLP, ML, Cluster).

Reads the small result tables that the EMR run wrote (website-source/data/nlp and /ml) and
writes PNGs to website-source/images/{nlp,ml,cluster}. Runs on a laptop in a few seconds:
    python code/reporting/m2_figures.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "website-source" / "data"
IMG = REPO / "website-source" / "images"

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
})


def save(fig, sub, name):
    (IMG / sub).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMG / sub / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"images/{sub}/{name}.png")


# ---- NLP ----------------------------------------------------------------------------------
weekly = pd.read_csv(DATA / "nlp" / "sentiment_weekly.csv", parse_dates=["week"])
big3 = weekly[weekly.player.isin(["Federer", "Nadal", "Djokovic"])].copy()
big3["month"] = big3.week.dt.to_period("M").dt.to_timestamp()
big3["weighted"] = big3.mean_compound * big3.mentions
m = big3.groupby(["player", "month"])[["weighted", "mentions"]].sum().reset_index()
fig, ax = plt.subplots(figsize=(9, 4))
for p, c in [("Federer", BLUE), ("Nadal", ORANGE), ("Djokovic", AQUA)]:
    d = m[m.player == p].set_index("month").sort_index()
    d = d[d.index >= "2013-01-01"]
    s = d.weighted.rolling(3, min_periods=2).sum() / d.mentions.rolling(3, min_periods=2).sum()
    ax.plot(s.index, s.values, color=c, lw=2, label=p)
ax.set_title("Mean sentiment toward the Big 3 (3-month rolling, VADER + tennis lexicon)")
ax.set_ylabel("mean compound score")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(loc="lower left", ncol=3)
save(fig, "nlp", "big3_sentiment_monthly")

players = pd.read_csv(DATA / "nlp" / "sentiment_by_player.csv").sort_values("mean_compound")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(players.player, players.mean_compound, color=players.tour.map({"ATP": BLUE, "WTA": ORANGE}),
        height=0.7)
ax.set_title("Mean sentiment per player, 2012–2018")
ax.set_xlabel("mean compound score (−1 to +1)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=["ATP (men)", "WTA (women)"], loc="lower right")
save(fig, "nlp", "sentiment_by_player")

wl = pd.read_csv(DATA / "nlp" / "sentiment_winner_loser.csv")
order = ["match", "post-match", "result"]
names = {"match": "Match threads\n(during the match)", "post-match": "Post-match threads",
         "result": "Result posts"}
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.26
for i, (role, c) in enumerate([("winner", BLUE), ("loser", ORANGE), ("other player", GRAY)]):
    d = wl[wl.role == role].set_index("thread_type").reindex(order)
    xs = [k + (i - 1) * (w + 0.02) for k in range(len(order))]
    ax.bar(xs, d.mean_compound, width=w, color=c, label=role.capitalize())
    for x, v in zip(xs, d.mean_compound):
        ax.text(x, v + 0.005, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks(range(len(order)), [names[o] for o in order])
ax.set_title("Sentiment toward the eventual winner and loser")
ax.set_ylabel("mean compound score")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "nlp", "winner_loser")

# ---- ML -----------------------------------------------------------------------------------
LABELS = {"round_stage": "Round (later = higher)", "level = Grand Slam": "Grand Slam",
          "big3_players": "Big 3 players in the match", "year": "Year",
          "log_best_rank": "Best ranking in the match (log)", "rank_gap": "Ranking gap (log)",
          "sets": "Sets played", "level = Masters / Premier": "Masters / Premier",
          "minutes": "Match length (minutes)", "level = Tour Finals": "Tour Finals",
          "upset": "Upset", "best_of_5": "Best of five", "wta": "WTA (women's) match",
          "surface = Clay": "Clay", "surface = Grass": "Grass", "surface = Carpet": "Carpet",
          "retired": "Retirement"}
imp = pd.read_csv(DATA / "ml" / "feature_importance.csv")
g = imp[imp.model == "Gradient-boosted trees"].nlargest(12, "importance").sort_values("importance")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(g.feature.map(LABELS), g.importance, color=BLUE, height=0.65)
for y, v in enumerate(g.importance):
    ax.text(v + 0.003, y, f"{v:.2f}", va="center", fontsize=8, color=INK2)
ax.set_title("What drives match attention: gradient-boosted trees feature importance")
ax.set_xlabel("importance (share of total)")
ax.grid(axis="y", visible=False)
save(fig, "ml", "feature_importance")

pred = pd.read_csv(DATA / "ml" / "test_predictions.csv")
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(pred.label, pred.prediction, s=14, color=BLUE, alpha=0.45, edgecolor="none")
lim = [0, max(pred.label.max(), pred.prediction.max()) + 0.3]
ax.plot(lim, lim, color=GRAY, lw=1, ls="--")
ax.text(lim[1] * 0.97, lim[1] * 0.9, "perfect prediction", ha="right", color=INK2, fontsize=8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_title("Test set: predicted vs actual")
ax.set_xlabel("actual log(1 + comments)")
ax.set_ylabel("predicted log(1 + comments)")
save(fig, "ml", "pred_vs_actual")

# ---- Cluster -------------------------------------------------------------------------------
# Times from the full EMR run (cluster j-072340614UFI7ED7V0GP, 28 Nov 2026, UTC) and the
# matching runs on the single EC2 instance (Spark local[2]).
t0 = pd.Timestamp("2026-11-28 20:59:30")
phases = [("Provisioning + bootstrap", "20:59:30", "21:03:38", GRAY),
          ("05 sentiment (1.8M comments)", "21:03:38", "21:09:24", BLUE),
          ("06 attention model", "21:09:29", "21:12:29", ORANGE),
          ("Auto-terminate", "21:12:29", "21:14:23", GRAY)]
fig, ax = plt.subplots(figsize=(9, 2.8))
for i, (name, a, b, c) in enumerate(phases):
    s = (pd.Timestamp(f"2026-11-28 {a}") - t0).total_seconds() / 60
    e = (pd.Timestamp(f"2026-11-28 {b}") - t0).total_seconds() / 60
    ax.barh(i, e - s, left=s, color=c, height=0.55)
    ax.text(e + 0.2, i, f"{e - s:.1f} min", va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(phases)), [p[0] for p in phases])
ax.invert_yaxis()
ax.set_xlabel("minutes since cluster creation")
ax.set_title("Full EMR run: about 15 minutes from start to termination")
ax.grid(axis="y", visible=False)
save(fig, "cluster", "emr_timeline")

stages = ["features", "linear_regression", "random_forest", "gbt_cross_validation"]
names = ["Features", "Linear\nregression", "Random\nforest", "GBT 3-fold CV\n(4 settings)"]
ec2 = [15.2, 10.8, 14.2, 257.5]
emr = [13.9, 7.6, 7.0, 128.6]
fig, ax = plt.subplots(figsize=(8, 3.8))
xs = range(len(stages))
ax.bar([x - 0.2 for x in xs], ec2, width=0.38, color=GRAY, label="EC2, 2 cores (local mode)")
ax.bar([x + 0.2 for x in xs], emr, width=0.38, color=BLUE, label="EMR, 2 executors × 4 cores")
for x, a, b in zip(xs, ec2, emr):
    ax.text(x - 0.2, a + 3, f"{a:.0f}s", ha="center", fontsize=8, color=INK2)
    ax.text(x + 0.2, b + 3, f"{b:.0f}s", ha="center", fontsize=8, color=INK2)
ax.set_xticks(list(xs), names)
ax.set_ylabel("seconds")
ax.set_title("Attention model, same data and code: time per stage")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "cluster", "model_stage_times")

# ---- Single-player comments only (07_single_player_check.py) ---------------------------------
single = pd.read_csv(DATA / "nlp" / "single_monthly.csv", parse_dates=["month"])
single["weighted"] = single.mean_compound * single.mentions


def rolling(player, window=6):
    """Mention-weighted rolling mean of monthly sentiment."""
    d = single[single.player == player].set_index("month").sort_index().asfreq("MS")
    return (d.weighted.rolling(window, min_periods=window).sum()
            / d.mentions.rolling(window, min_periods=window).sum())


# Grand Slam titles, dated by the month of the final.
TITLES = {"Federer": ["2017-01", "2017-07", "2018-01"],
          "Nadal": ["2013-06", "2013-09", "2014-06", "2017-06", "2017-09", "2018-06"],
          "Djokovic": ["2013-01", "2014-07", "2015-02", "2015-07", "2015-09", "2016-01", "2016-06",
                       "2018-07", "2018-09"]}
base = rolling("All players")
fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True, sharey=True)
for ax, (p, c) in zip(axes, [("Federer", BLUE), ("Nadal", ORANGE), ("Djokovic", AQUA)]):
    d = (rolling(p) - base).loc["2013-01-01":]
    ax.axhline(0, color=GRAY, lw=1)
    ax.plot(d.index, d.values, color=c, lw=2)
    t = pd.to_datetime([x + "-01" for x in TITLES[p]])
    ax.plot(t, d.reindex(t).values, "o", color=c, ms=8, mec="white", mew=1.5)
    ax.set_title(p, fontsize=11)
axes[1].set_ylabel("sentiment minus the all-player average")
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlabel("6-month rolling average of single-player comments; dots mark Grand Slam titles")
save(fig, "nlp", "big3_vs_average")

gap = pd.read_csv(DATA / "nlp" / "single_winner_loser_gap.csv").set_index("thread_type")
fig, ax = plt.subplots(figsize=(8, 2.8))
rows = [("post-match", "Post-match threads"), ("match", "Match threads"), ("result", "Result posts")]
for y, (k, _) in enumerate(rows):
    g = gap.loc[k]
    ax.plot([g.ci_low, g.ci_high], [y, y], color=BLUE, lw=2)
    ax.plot(g.mean_gap, y, "o", color=BLUE, ms=9)
    ax.text(g.ci_high + 0.006, y, f"{g.mean_gap:.2f}  (winner higher in {g.share_winner_higher:.0%} of {int(g.threads)} threads)",
            va="center", fontsize=9, color=INK2)
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(3), [r[1] for r in rows])
ax.set_ylim(2.5, -0.5)
ax.set_xlim(-0.01, 0.33)
ax.grid(axis="y", visible=False)
ax.set_xlabel("winner's mean sentiment minus loser's, same thread (95% interval)")
ax.set_title("Winners are discussed more positively than losers")
save(fig, "nlp", "winner_loser_gap")

s = single[(single.player == "Serena Williams") & (single.month >= "2017-01-01")]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axhline(0, color=GRAY, lw=1)
ax.plot(s.month, s.mean_compound, color=ORANGE, lw=2)
low = s[s.month == "2018-09-01"].iloc[0]
ax.plot(low.month, low.mean_compound, "o", color=ORANGE, ms=9)
ax.annotate(f"September 2018: {low.mean_compound:.2f}".replace("-", "\u2212")
            + f"\n{int(low.mentions):,} mentions, {low.share_negative:.1%} negative",
            (low.month, low.mean_compound), xytext=(-12, 0), textcoords="offset points", ha="right",
            va="center", fontsize=9, color=INK2)
ax.set_title("Serena Williams: monthly sentiment around the 2018 US Open final")
ax.set_ylabel("mean compound score")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
save(fig, "nlp", "serena_2018")

players1 = pd.read_csv(DATA / "nlp" / "single_by_player.csv").sort_values("mean_compound")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(players1.player, players1.mean_compound, color=players1.tour.map({"ATP": BLUE, "WTA": ORANGE}), height=0.7)
ax.set_title("Mean sentiment per player, comments naming one player")
ax.set_xlabel("mean compound score (\u22121 to +1)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=["ATP (men)", "WTA (women)"], loc="lower right")
save(fig, "nlp", "single_by_player")

y = single[single.player.isin(["Federer", "Nadal", "Djokovic", "All players"])].copy()
y = y.groupby(["player", y.month.dt.year])[["weighted", "mentions"]].sum()
y = (y.weighted / y.mentions).unstack(0)
fig, ax = plt.subplots(figsize=(8, 4))
for p, c, ls in [("Federer", BLUE, "-"), ("Nadal", ORANGE, "-"), ("Djokovic", AQUA, "-"), ("All players", GRAY, "--")]:
    ax.plot(y.index, y[p], color=c, lw=2, ls=ls, marker="o", ms=5, label=p)
ax.set_title("Sentiment per year, comments naming one player")
ax.set_ylabel("mean compound score")
ax.legend(loc="upper right")
save(fig, "nlp", "big3_yearly")
