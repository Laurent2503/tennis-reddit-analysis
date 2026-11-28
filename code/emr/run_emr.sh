#!/usr/bin/env bash
# Milestone 2 on an EMR Spark cluster: start a cluster, run the sentiment job (05) and the
# attention model (06) as EMR steps, and shut the cluster down when the steps are done.
#
# Run from the repository root on the EC2 instance, inside tmux:
#     export BUCKET=tennis-reddit-ljc-2026
#     bash code/emr/run_emr.sh            # full data
#     bash code/emr/run_emr.sh --sample   # 1% sample (quick, cheap test of the cluster setup)
#
# Cost with the defaults (1 primary + 2 core m5.xlarge): about $0.75 per hour for the whole
# cluster. --auto-terminate stops billing as soon as the last step finishes, also if a step fails.
set -euo pipefail

: "${BUCKET:?Set BUCKET first, e.g. export BUCKET=tennis-reddit-ljc-2026}"
RELEASE="${EMR_RELEASE:-emr-7.2.0}"      # Spark 3.5
TYPE="${INSTANCE_TYPE:-m5.xlarge}"       # 4 vCPU, 16 GB RAM per node
CORE_NODES="${CORE_NODES:-2}"
SAMPLE=""; RUN="full"
if [ "${1:-}" = "--sample" ]; then SAMPLE="--sample"; RUN="sample"; fi

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"
CODE="s3://$BUCKET/code"
OUT="s3://$BUCKET/results/$RUN"

# 1. Network: put the cluster in the same subnet as this EC2 instance (instance metadata).
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
md() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
REGION=$(md placement/region)
MAC=$(md mac)
SUBNET=$(md "network/interfaces/macs/$MAC/subnet-id")
export AWS_DEFAULT_REGION="$REGION"
echo "region $REGION, subnet $SUBNET"

# 2. Upload the code. Shared modules go in one zip that Spark puts on every worker's path.
TMP=$(mktemp -d)
(cd code/common && python3 -m zipfile -c "$TMP/common.zip" players.py sparkjob.py sentiment.py)
aws s3 cp "$TMP/common.zip" "$CODE/common.zip" --only-show-errors
aws s3 cp code/nlp/05_sentiment.py "$CODE/05_sentiment.py" --only-show-errors
aws s3 cp code/ml/06_attention_model.py "$CODE/06_attention_model.py" --only-show-errors
aws s3 cp code/emr/bootstrap.sh "$CODE/bootstrap.sh" --only-show-errors
echo "code uploaded to $CODE"

# Inputs must already be on S3 (from steps 02 and 04).
for p in parquet/subreddit-tennis/comments parquet/linked_threads parquet/match_attention; do
  aws s3 ls "s3://$BUCKET/$p/" > /dev/null || { echo "missing s3://$BUCKET/$p - run: aws s3 sync ~/data/parquet s3://$BUCKET/parquet"; exit 1; }
done

# 3. Steps: each is one spark-submit on the cluster.
cat > "$TMP/steps.json" <<EOF
[
  {"Type": "Spark", "Name": "05 sentiment ($RUN)", "ActionOnFailure": "CONTINUE",
   "Args": ["--deploy-mode", "client", "--py-files", "$CODE/common.zip", "$CODE/05_sentiment.py",
            "--data", "s3://$BUCKET/parquet", "--out", "$OUT/nlp" $( [ -n "$SAMPLE" ] && echo ', "--sample"' )]},
  {"Type": "Spark", "Name": "06 attention model", "ActionOnFailure": "CONTINUE",
   "Args": ["--deploy-mode", "client", "--py-files", "$CODE/common.zip", "$CODE/06_attention_model.py",
            "--data", "s3://$BUCKET/parquet", "--out", "$OUT/ml"]}
]
EOF
# Give each node's executor all of its cores and memory, and run Python (driver and workers)
# from the virtual environment the bootstrap action created.
cat > "$TMP/config.json" <<EOF
[
  {"Classification": "spark", "Properties": {"maximizeResourceAllocation": "true"}},
  {"Classification": "spark-defaults", "Properties": {
     "spark.pyspark.python": "/opt/venv/bin/python",
     "spark.pyspark.driver.python": "/opt/venv/bin/python"}},
  {"Classification": "spark-env", "Properties": {}, "Configurations": [
     {"Classification": "export", "Properties": {
        "PYSPARK_PYTHON": "/opt/venv/bin/python",
        "PYSPARK_DRIVER_PYTHON": "/opt/venv/bin/python"}}]}
]
EOF

# 4. Start the cluster.
CLUSTER=$(aws emr create-cluster \
  --name "tennis-milestone2-$RUN" \
  --release-label "$RELEASE" \
  --applications Name=Spark \
  --instance-groups "InstanceGroupType=MASTER,InstanceCount=1,InstanceType=$TYPE" \
                    "InstanceGroupType=CORE,InstanceCount=$CORE_NODES,InstanceType=$TYPE" \
  --service-role "${SERVICE_ROLE:-EMR_DefaultRole}" \
  --ec2-attributes "SubnetId=$SUBNET,InstanceProfile=${INSTANCE_PROFILE:-EMR_EC2_DefaultRole}" \
  --bootstrap-actions "Path=$CODE/bootstrap.sh,Name=python-packages" \
  --configurations "file://$TMP/config.json" \
  --steps "file://$TMP/steps.json" \
  --log-uri "s3://$BUCKET/emr-logs/" \
  --auto-terminate \
  --query ClusterId --output text)
echo "cluster $CLUSTER started at $(date -u +%H:%M) UTC"
echo "console: https://$REGION.console.aws.amazon.com/emr/home?region=$REGION#/clusterDetails/$CLUSTER"

# 5. Wait, printing the cluster and step states once a minute.
while true; do
  STATE=$(aws emr describe-cluster --cluster-id "$CLUSTER" --query Cluster.Status.State --output text)
  STEPS=$(aws emr list-steps --cluster-id "$CLUSTER" --query 'Steps[].[Name,Status.State]' --output text | tr '\t\n' ': ' )
  echo "$(date -u +%H:%M:%S) cluster=$STATE | $STEPS"
  case "$STATE" in TERMINATED|TERMINATED_WITH_ERRORS) break ;; esac
  sleep 60
done
aws emr describe-cluster --cluster-id "$CLUSTER" --query Cluster.Status.StateChangeReason --output text
aws emr list-steps --cluster-id "$CLUSTER" \
  --query 'Steps[].[Name,Status.State,Status.Timeline.StartDateTime,Status.Timeline.EndDateTime]' --output table

# 6. Download the result tables.
DEST="$HOME/data/results/emr_$RUN"
aws s3 sync "$OUT" "$DEST" --only-show-errors
echo "results in $DEST:"; ls -R "$DEST"
echo "Step logs (if a step failed): aws s3 ls s3://$BUCKET/emr-logs/$CLUSTER/steps/ --recursive"
