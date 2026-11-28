"""Shared helpers for the milestone 2 Spark jobs (sentiment and attention model).

The same script runs in two places:

- on the EC2 instance in Spark local mode (`--local`), reading ~/data/parquet, for testing;
- on an EMR cluster, reading and writing S3 (`--data s3://<bucket>/parquet`).

Small result tables are written as single CSV / JSON files. When the output folder is on S3
the file is written on the driver first and copied with the AWS CLI (installed on EMR nodes
and on the EC2 instance), so no extra Python packages are needed.
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

YEARS = (2012, 2018)

ACCENTS = "áàâäãåāăąćčçďđéèêëēėęěíìîïīįłľĺńňñóòôöõøőřśšşșťţțúùûüůűūýÿžźżğ"
PLAIN = "aaaaaaaaacccddeeeeeeeeiiiiiilllnnnooooooorsssstttuuuuuuuyyzzzg"


def plain_lower(c):
    """Lowercase and strip accents (Spark column), so "Čilić" matches "cilic"."""
    return F.translate(F.lower(c), ACCENTS, PLAIN)


def plain_lower_py(s):
    """Same as plain_lower, for plain Python strings (used inside UDFs)."""
    return s.lower().translate(str.maketrans(ACCENTS, PLAIN))


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", default=str(Path.home() / "data" / "parquet"),
                   help="Base folder with the parquet data (local path or s3://bucket/parquet)")
    p.add_argument("--out", default=None,
                   help="Folder for result tables (local path or s3://bucket/results/...)")
    p.add_argument("--sample", action="store_true", help="Use the 1%% comment sample")
    p.add_argument("--local", action="store_true", help="Run Spark in local mode on this machine")
    return p.parse_args()


def get_spark(app, local):
    b = SparkSession.builder.appName(app).config("spark.sql.session.timeZone", "UTC")
    if local:
        # Spark 3.5's Arrow (used by pandas UDFs) does not work on Java 21, Ubuntu's default.
        # Use Java 17 if it is installed (sudo apt install -y openjdk-17-jdk-headless).
        jdk17 = sorted(Path("/usr/lib/jvm").glob("java-17-openjdk-*"))
        if jdk17 and "17" not in os.environ.get("JAVA_HOME", ""):
            os.environ["JAVA_HOME"] = str(jdk17[0])
            print("using Java 17:", jdk17[0])
        # Same settings as the EDA notebook on the 2-vCPU / 7.6 GB EC2 instance.
        # The Java flags let Arrow (used by pandas UDFs) access memory on Java 17+.
        java_opts = "-Dio.netty.tryReflectionSetAccessible=true --add-opens=java.base/java.nio=ALL-UNNAMED"
        b = (b.master("local[2]")
             .config("spark.driver.memory", "5g")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.driver.extraJavaOptions", java_opts)
             .config("spark.executor.extraJavaOptions", java_opts))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    if local:
        # Ship the shared modules to the Python workers (on EMR, --py-files does this).
        for f in sorted(Path(__file__).resolve().parent.glob("*.py")):
            spark.sparkContext.addPyFile(str(f))
    return spark


def cluster_info(spark):
    """What the job ran on, for the cluster usage write-up."""
    sc = spark.sparkContext
    executors = sc._jsc.sc().getExecutorMemoryStatus().size() - 1  # minus the driver
    return {
        "master": sc.master,
        "executors": max(executors, 0),
        "default_parallelism": sc.defaultParallelism,
        "executor_memory": spark.conf.get("spark.executor.memory", "n/a"),
        "executor_cores": spark.conf.get("spark.executor.cores", "n/a"),
        "spark_version": spark.version,
        "app_id": sc.applicationId,
    }


class Output:
    """Writes small result files to a local folder or to S3."""

    def __init__(self, out):
        self.out = out.rstrip("/")
        self.s3 = self.out.startswith("s3://")
        if not self.s3:
            Path(self.out).mkdir(parents=True, exist_ok=True)

    def _put(self, name, write):
        if self.s3:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, name)
                write(path)
                subprocess.run(["aws", "s3", "cp", path, f"{self.out}/{name}", "--only-show-errors"],
                               check=True)
        else:
            write(os.path.join(self.out, name))
        print("wrote", f"{self.out}/{name}")

    def csv(self, pdf, name):
        self._put(f"{name}.csv", lambda p: pdf.to_csv(p, index=False))

    def json(self, obj, name):
        def write(p):
            with open(p, "w") as f:
                json.dump(obj, f, indent=2, default=str)
        self._put(f"{name}.json", write)


class Timer:
    """Records how long each stage takes (wall-clock seconds)."""

    def __init__(self):
        self.start = time.time()
        self.last = self.start
        self.stages = {}

    def lap(self, name):
        now = time.time()
        self.stages[name] = round(now - self.last, 1)
        self.last = now
        print(f"[{name}] {self.stages[name]:.1f}s")

    def total(self):
        return round(time.time() - self.start, 1)
