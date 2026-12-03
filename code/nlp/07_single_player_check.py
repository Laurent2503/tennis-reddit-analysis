"""Step 7: repeat the sentiment findings using only comments that name one player.

A hand check of 100 scored mentions found about 60% correct overall, but about 90% for comments
that name a single player. Comments that compare players are the problem: VADER scores the text,
not who it is about. This job keeps only single-player mentions and recomputes the main tables.

It reads the mentions that 05_sentiment.py already scored, so nothing is scored again and no
cluster is needed. On the EC2 instance:
    aws s3 sync s3://$BUCKET/parquet/mention_sentiment ~/data/parquet/mention_sentiment
    python code/nlp/07_single_player_check.py --local
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from pyspark.sql import functions as F

from players import PLAYERS
from sparkjob import Output, Timer, get_spark, parse_args, plain_lower

args = parse_args(__doc__)
suffix = "_sample" if args.sample else ""
out = Output(args.out or str(Path.home() / "data" / "results" / f"nlp_single{suffix}"))
data = args.data.rstrip("/")
spark = get_spark("single-player-check", args.local)
timer = Timer()

mentions = spark.read.parquet(f"{data}/mention_sentiment{suffix}")
single = mentions.filter(F.col("n_players") == 1).cache()
n_all, n_single = mentions.count(), single.count()
summary = {"mentions_all": n_all, "mentions_single": n_single, "share_single": n_single / n_all}


def agg(df, *by):
    return df.groupBy(*by).agg(
        F.count("*").alias("mentions"),
        F.avg("compound").alias("mean_compound"),
        F.avg((F.col("label") == "positive").cast("int")).alias("share_positive"),
        F.avg((F.col("label") == "negative").cast("int")).alias("share_negative"),
    )


out.csv(agg(single, "player", "tour").orderBy(F.desc("mentions")).toPandas().round(4),
        "single_by_player")

# Monthly sentiment per player, plus the average over all players ("All players") as the baseline.
by_month = single.withColumn("month", F.trunc("date", "month"))
monthly = agg(by_month, "player", "month").unionByName(
    agg(by_month.withColumn("player", F.lit("All players")), "player", "month"))
out.csv(monthly.orderBy("player", "month").toPandas().round(4), "single_monthly")
timer.lap("players_and_months")

# Winner vs loser in linked threads (same name matching as 05_sentiment.py).
FIRST = {"Andy Murray": "andy", "Serena Williams": "serena", "Venus Williams": "venus", "A. Zverev": "alexander"}
pmap = spark.createDataFrame(
    [(p, p.lower().replace(".", "").split()[-1], FIRST.get(p)) for p in PLAYERS],
    "player string, ptok string, pfirst string")


def is_player(name_col, tok_col):
    first_ok = F.col("pfirst").isNull() | plain_lower(F.col(name_col)).startswith(F.col("pfirst"))
    return (F.col("ptok") == F.col(tok_col)) & first_ok


linked = spark.read.parquet(f"{data}/linked_threads").select(
    "thread_id", "thread_type", "winner_name", "loser_name", "w_tok", "l_tok")
roles = (
    single.join(linked, "thread_id").join(F.broadcast(pmap), "player")
    .withColumn("role", F.when(is_player("winner_name", "w_tok"), "winner")
                         .when(is_player("loser_name", "l_tok"), "loser")
                         .otherwise("other player"))
    .cache()
)
out.csv(agg(roles, "thread_type", "role").orderBy("thread_type", "role").toPandas().round(4),
        "single_winner_loser")

# Same comparison inside each thread: winner's mean minus loser's mean, for threads that have both.
# Every thread counts once, so a few huge threads cannot produce the gap on their own.
gaps = (
    roles.groupBy("thread_type", "thread_id").pivot("role", ["winner", "loser"]).agg(F.avg("compound"))
    .dropna(subset=["winner", "loser"])
    .withColumn("gap", F.col("winner") - F.col("loser"))
    .groupBy("thread_type")
    .agg(F.count("*").alias("threads"), F.avg("gap").alias("mean_gap"),
         (F.stddev("gap") / F.sqrt(F.count("*"))).alias("std_error"),
         F.avg((F.col("gap") > 0).cast("int")).alias("share_winner_higher"))
    .orderBy("thread_type").toPandas()
)
gaps["ci_low"] = gaps.mean_gap - 1.96 * gaps.std_error
gaps["ci_high"] = gaps.mean_gap + 1.96 * gaps.std_error
out.csv(gaps.round(4), "single_winner_loser_gap")
timer.lap("winner_vs_loser")

summary["seconds"] = {**timer.stages, "total": timer.total()}
out.json(summary, "single_summary")
print(summary)
print(gaps.round(3).to_string(index=False))
spark.stop()
