# What Makes Tennis Fans Talk?

DSAN 6000 final project. Joins the ConvoKit r/tennis Reddit corpus with Jeff Sackmann's
ATP/WTA match data to study what drives fan attention and sentiment. Processing runs in
Apache Spark on AWS.

Website: https://laurent2503.github.io/tennis-reddit-analysis/

## Layout

- `code/eda` — steps 01–04: download, convert to parquet, match data, EDA notebook
- `code/nlp/05_sentiment.py` — VADER sentiment (with a tennis lexicon) for every player mention
- `code/ml/06_attention_model.py` — Spark MLlib regression of comments per match
- `code/emr/run_emr.sh` — runs 05 and 06 on an EMR cluster that shuts itself down
- `code/common` — player dictionary, sentiment and Spark helpers shared by the jobs
- `data/` — local data (gitignored; full data lives in S3)
- `website-source/` — Quarto site source; small outputs go in `images/` and `data/`
- `docs/` — rendered site served by GitHub Pages (built with `quarto render`)

## Build the site

```bash
cd website-source && quarto render
```
