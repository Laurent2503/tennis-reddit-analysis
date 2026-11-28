"""Step 5: sentiment for every player mention (milestone 2).

1. Finds player mentions in every r/tennis comment, 2012-2018 (same dictionary as the EDA).
2. Scores each mention with VADER, twice: the standard lexicon and the tennis-slang lexicon
   (code/common/sentiment.py). Scoring runs in a pandas UDF, so each Spark task scores a whole
   batch of comments at once in Python.
3. Writes one row per mention to parquet (input for milestone 3), plus small tables:
   sentiment per player, per player per week, toward the winner vs the loser of linked
   matches, and a random sample of 100 mentions to check by hand.

Test on the EC2 instance (1% sample, Spark local mode):
    python code/nlp/05_sentiment.py --local --sample
On EMR the cluster launcher (code/emr/run_emr.sh) submits it with S3 paths.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # local runs; EMR uses --py-files

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import types as T

import sentiment
from players import PLAYERS, pattern
from sparkjob import YEARS, Output, Timer, cluster_info, get_spark, parse_args, plain_lower

args = parse_args(__doc__)
mode = "sample" if args.sample else "full"
out = Output(args.out or str(Path.home() / "data" / "results" / ("nlp_sample" if args.sample else "nlp")))
data = args.data.rstrip("/")
spark = get_spark(f"sentiment-{mode}", args.local)
timer = Timer()
summary = {"mode": mode, "cluster": cluster_info(spark)}
print(summary)

# ---- 1. Load comments and find player mentions ---------------------------------------
comments = (
    spark.read.parquet(f"{data}/subreddit-tennis/" + ("comments_sample" if args.sample else "comments"))
    .filter(F.col("year").between(*YEARS))
    .filter(F.col("text").isNotNull() & ~F.col("text").isin("[deleted]", "[removed]"))
    .select("id", "thread_id", "author", "text", "score", "date", "year", "is_post")
)

text_plain = plain_lower(F.col("text"))
flags = F.filter(F.array(*[F.when(text_plain.rlike(pattern(p)), F.lit(p)) for p in PLAYERS]),
                 lambda x: x.isNotNull())
mentions = (
    comments.withColumn("players", flags)
    .withColumn("n_players", F.size("players"))
    .filter(F.col("n_players") > 0)
    .select("*", F.explode("players").alias("player"))
    .drop("players")
)
# Spread the scoring evenly over all executor cores.
n_parts = max(16, spark.sparkContext.defaultParallelism * 3)
mentions = mentions.repartition(n_parts).cache()
n_comments = comments.count()
n_mentions = mentions.count()
summary.update(comments=n_comments, mentions=n_mentions, partitions=n_parts)
timer.lap("load_and_find_mentions")

# ---- 2. Score with VADER in a pandas UDF --------------------------------------------
schema = T.StructType([T.StructField("compound_base", T.DoubleType()),
                       T.StructField("compound", T.DoubleType())])


@F.pandas_udf(schema)
def vader(text: pd.Series, player: pd.Series, n_players: pd.Series) -> pd.DataFrame:
    base, tennis = sentiment.score(text.tolist(), player.tolist(), n_players.tolist())
    return pd.DataFrame({"compound_base": base, "compound": tennis})


def label(c):
    # Standard VADER cut-offs: >= 0.05 positive, <= -0.05 negative, otherwise neutral.
    return F.when(c >= 0.05, "positive").when(c <= -0.05, "negative").otherwise("neutral")


scored = (
    mentions.withColumn("s", vader("text", "player", "n_players"))
    .select("*", "s.compound_base", "s.compound").drop("s")
    .withColumn("label", label(F.col("compound")))
    .withColumn("label_base", label(F.col("compound_base")))
    .withColumn("week", F.date_trunc("week", "date").cast("date"))
    .withColumn("tour", F.create_map(*[F.lit(x) for p, v in PLAYERS.items() for x in (p, v[0])])[F.col("player")])
)
mention_path = f"{data}/mention_sentiment" + ("_sample" if args.sample else "")
scored.drop("text").write.mode("overwrite").partitionBy("year").parquet(mention_path)
scored = spark.read.parquet(mention_path).cache()  # read back: the UDF runs only once
scored.count()
summary["mention_parquet"] = mention_path
timer.lap("score_and_write_mentions")

# ---- 3. Summary tables --------------------------------------------------------------
def agg(df, *by):
    return df.groupBy(*by).agg(
        F.count("*").alias("mentions"),
        F.round(F.avg("compound"), 4).alias("mean_compound"),
        F.round(F.avg("compound_base"), 4).alias("mean_compound_base"),
        F.round(F.avg((F.col("label") == "positive").cast("int")), 4).alias("share_positive"),
        F.round(F.avg((F.col("label") == "negative").cast("int")), 4).alias("share_negative"),
    )

by_player = agg(scored, "player", "tour").orderBy(F.desc("mentions")).toPandas()
out.csv(by_player, "sentiment_by_player")

weekly = agg(scored, "player", "week").orderBy("player", "week").toPandas()
out.csv(weekly, "sentiment_weekly")

by_year = agg(scored, "year").orderBy("year").toPandas()
out.csv(by_year, "sentiment_by_year")

# How much the tennis lexicon changes the results.
changes = (scored.groupBy("label_base", "label").count().orderBy("label_base", "label").toPandas())
out.csv(changes, "lexicon_label_changes")
summary["share_label_changed_by_lexicon"] = float(
    changes.loc[changes.label_base != changes.label, "count"].sum() / changes["count"].sum())
summary["label_shares"] = (scored.groupBy("label").count().toPandas()
                           .set_index("label")["count"].div(n_mentions).round(4).to_dict())
timer.lap("summary_tables")

# ---- 4. Winner vs loser in threads linked to a match ----------------------------------
# Players whose surname is shared or who have a namesake on tour need a first-name check.
FIRST = {"Andy Murray": "andy", "Serena Williams": "serena", "Venus Williams": "venus", "A. Zverev": "alexander"}
pmap = spark.createDataFrame(
    [(p, p.lower().replace(".", "").split()[-1], FIRST.get(p)) for p in PLAYERS],
    "player string, ptok string, pfirst string")


def is_player(name_col, tok_col):
    first_ok = F.col("pfirst").isNull() | plain_lower(F.col(name_col)).startswith(F.col("pfirst"))
    return (F.col("ptok") == F.col(tok_col)) & first_ok


linked = spark.read.parquet(f"{data}/linked_threads").select(
    "thread_id", "thread_type", "tourney_level", "winner_name", "loser_name", "w_tok", "l_tok")
roles = (
    scored.join(linked, "thread_id").join(F.broadcast(pmap), "player")
    .withColumn("role", F.when(is_player("winner_name", "w_tok"), "winner")
                         .when(is_player("loser_name", "l_tok"), "loser")
                         .otherwise("other player"))
)
winner_loser = agg(roles, "thread_type", "role").orderBy("thread_type", "role").toPandas()
out.csv(winner_loser, "sentiment_winner_loser")
timer.lap("winner_vs_loser")

# ---- 5. Hand-check sample ---------------------------------------------------------------
# 100 random mentions with their text. Add a column "correct" (yes / no) and report the share.
frac = min(1.0, 400 / max(n_mentions, 1))
check = (
    mentions.sample(fraction=frac, seed=11).limit(400)
    .join(scored.select("id", "player", "compound_base", "compound", "label"), ["id", "player"])
    .orderBy(F.rand(seed=11)).limit(100)
    .select("id", "player", "n_players", "label", "compound", "compound_base",
            F.substring("text", 1, 600).alias("text"))
    .toPandas()
)
check["correct"] = ""
out.csv(check, "sentiment_hand_check")
timer.lap("hand_check_sample")

summary["seconds"] = {**timer.stages, "total": timer.total()}
out.json(summary, "sentiment_summary")
print(summary)
spark.stop()
