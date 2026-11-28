"""Step 6: what drives match attention? A Spark MLlib regression (milestone 2).

Input: `match_attention` from the EDA notebook, one row per ATP/WTA match that has at least one
linked r/tennis thread (match thread, post-match thread or result post).

Target: log(1 + total comments across the match's threads). Comment counts are very skewed
(a median result post has 1 comment, a Grand Slam final thousands), so the log scale keeps a
few huge threads from dominating the fit.

Features describe the match, not the discussion:
    event level, round, surface, tour, best of five, Big 3 players involved,
    best ranking in the match, ranking gap, upset, match length, sets played, retirement, year.
"Has a Match Thread" is left out on purpose: moderators open match threads for matches they
already expect to be popular, so it is a consequence of attention rather than a cause.

Models (80/20 train/test split, fixed seed):
    1. Baseline: predict the training mean.
    2. Linear regression: coefficients read as % change in comments per unit of the feature.
    3. Random forest: feature importances.
    4. Gradient-boosted trees, tuned with 3-fold cross-validation over a small grid.

Run on the EC2 instance:
    python code/ml/06_attention_model.py --local
On EMR the cluster launcher (code/emr/run_emr.sh) submits it with S3 paths.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from sparkjob import Output, Timer, cluster_info, get_spark, parse_args

args = parse_args(__doc__)
out = Output(args.out or str(Path.home() / "data" / "results" / "ml"))
data = args.data.rstrip("/")
spark = get_spark("attention-model", args.local)
timer = Timer()
summary = {"cluster": cluster_info(spark)}
SEED = 42

# ---- 1. Features ------------------------------------------------------------------------
LEVEL = {"G": "Grand Slam", "F": "Tour Finals", "M": "Masters / Premier", "PM": "Masters / Premier",
         "P": "Masters / Premier"}
ROUND = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "RR": 4, "QF": 5, "SF": 6, "BR": 6, "F": 7}
BIG3 = "Federer|Nadal|Djokovic"


def mapping(d, col, default):
    m = F.create_map(*[F.lit(x) for kv in d.items() for x in kv])
    return F.coalesce(m[F.col(col)], F.lit(default))


wr = F.coalesce(F.col("winner_rank").cast("double"), F.lit(500.0))  # unranked -> 500
lr = F.coalesce(F.col("loser_rank").cast("double"), F.lit(500.0))
sets = F.size(F.filter(F.split(F.trim(F.col("score")), " "), lambda s: s.rlike(r"^\d+-\d+")))

df = (
    spark.read.parquet(f"{data}/match_attention")
    .withColumn("label", F.log1p(F.col("total_comments").cast("double")))
    .withColumn("level", mapping(LEVEL, "tourney_level", "Other"))
    .withColumn("round_stage", mapping(ROUND, "round", 3).cast("double"))
    .withColumn("surface", F.coalesce(F.col("surface"), F.lit("Hard")))
    .withColumn("wta", (F.col("tour") == "WTA").cast("double"))
    .withColumn("best_of_5", (F.col("best_of") == "5").cast("double"))
    .withColumn("big3_players", (F.col("winner_name").rlike(BIG3).cast("int")
                                 + F.col("loser_name").rlike(BIG3).cast("int")).cast("double"))
    .withColumn("log_best_rank", F.log(F.least(wr, lr)))
    .withColumn("rank_gap", F.abs(F.log(wr) - F.log(lr)))
    .withColumn("upset", (wr > lr).cast("double"))
    .withColumn("minutes", F.col("minutes").cast("double"))
    .withColumn("sets", sets.cast("double"))
    .withColumn("retired", F.col("score").rlike("RET|W/O|DEF").cast("double"))
    .withColumn("year", F.year("tourney_start").cast("double"))
    .cache()
)
med_minutes = df.approxQuantile("minutes", [0.5], 0.01)[0]
df = df.fillna({"minutes": med_minutes})
n = df.count()
summary["matches"] = n
summary["median_total_comments"] = df.approxQuantile("total_comments", [0.5], 0.0)[0]

NUMERIC = ["round_stage", "wta", "best_of_5", "big3_players", "log_best_rank", "rank_gap", "upset",
           "minutes", "sets", "retired", "year"]
CATEGORICAL = ["level", "surface"]
# The most frequent category of each variable is the reference level: it gets the last index
# ("frequencyAsc") and OneHotEncoder drops the last column, so linear coefficients for the other
# levels are relative to it. Test rows with a category unseen in training are skipped.
prep = [
    StringIndexer(inputCols=CATEGORICAL, outputCols=[c + "_idx" for c in CATEGORICAL],
                  stringOrderType="frequencyAsc", handleInvalid="skip"),
    OneHotEncoder(inputCols=[c + "_idx" for c in CATEGORICAL], outputCols=[c + "_oh" for c in CATEGORICAL]),
    VectorAssembler(inputCols=NUMERIC + [c + "_oh" for c in CATEGORICAL], outputCol="features"),
]
train, test = df.randomSplit([0.8, 0.2], seed=SEED)
train, test = train.cache(), test.cache()
summary["train_rows"], summary["test_rows"] = train.count(), test.count()
timer.lap("features")


def feature_names(frame):
    attrs = frame.schema["features"].metadata["ml_attr"]["attrs"]
    pairs = sorted((a["idx"], a["name"]) for group in attrs.values() for a in group)
    return [name.replace("_oh_", " = ") for _, name in pairs]


# ---- 2. Models ---------------------------------------------------------------------------
evals = {m: RegressionEvaluator(labelCol="label", metricName=m) for m in ["rmse", "mae", "r2"]}
metrics, importances = [], []


def evaluate(name, pred):
    row = {"model": name}
    row.update({m: round(e.evaluate(pred), 4) for m, e in evals.items()})
    metrics.append(row)
    print(row)


mean_label = train.agg(F.avg("label")).first()[0]
evaluate("Baseline (training mean)", test.withColumn("prediction", F.lit(mean_label)))

lin = Pipeline(stages=prep + [LinearRegression(labelCol="label", regParam=0.0)]).fit(train)
evaluate("Linear regression", lin.transform(test))
names = feature_names(lin.transform(test.limit(1)))
coefs = pd.DataFrame({"feature": names, "coefficient": lin.stages[-1].coefficients.toArray()})
coefs["pct_change_in_comments"] = coefs.coefficient.map(lambda b: round((math.exp(b) - 1) * 100, 1))
out.csv(coefs.round(4), "linear_coefficients")
timer.lap("linear_regression")

rf = Pipeline(stages=prep + [RandomForestRegressor(labelCol="label", numTrees=200, maxDepth=6,
                                                   seed=SEED)]).fit(train)
evaluate("Random forest", rf.transform(test))
importances += [{"model": "Random forest", "feature": f, "importance": float(v)}
                for f, v in zip(names, rf.stages[-1].featureImportances.toArray())]
timer.lap("random_forest")

gbt = GBTRegressor(labelCol="label", seed=SEED)
grid = (ParamGridBuilder().addGrid(gbt.maxDepth, [3, 5]).addGrid(gbt.stepSize, [0.05, 0.1])
        .addGrid(gbt.maxIter, [60]).build())
cv = CrossValidator(estimator=Pipeline(stages=prep + [gbt]), estimatorParamMaps=grid,
                    evaluator=evals["rmse"], numFolds=3, seed=SEED, parallelism=2).fit(train)
best = cv.bestModel.stages[-1]
summary["gbt_best_params"] = {"maxDepth": best.getMaxDepth(), "stepSize": best.getStepSize(),
                              "maxIter": best.getMaxIter()}
gbt_pred = cv.bestModel.transform(test)
evaluate("Gradient-boosted trees (CV)", gbt_pred)
importances += [{"model": "Gradient-boosted trees", "feature": f, "importance": float(v)}
                for f, v in zip(names, best.featureImportances.toArray())]
timer.lap("gbt_cross_validation")

# ---- 3. Outputs --------------------------------------------------------------------------
out.csv(pd.DataFrame(metrics), "model_metrics")
imp = pd.DataFrame(importances).sort_values(["model", "importance"], ascending=[True, False])
out.csv(imp.round(4), "feature_importance")
pred = (gbt_pred.select("tour", "tourney_name", "round", "winner_name", "loser_name", "has_match_thread",
                        "total_comments", "label", F.round("prediction", 4).alias("prediction"))
        .toPandas())
out.csv(pred, "test_predictions")

summary["metrics"] = metrics
summary["seconds"] = {**timer.stages, "total": timer.total()}
out.json(summary, "ml_summary")
print(summary)
spark.stop()
