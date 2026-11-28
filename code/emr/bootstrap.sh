#!/bin/bash
# EMR bootstrap action: runs on every node (primary and core) before Spark starts.
#
# Installs the packages the pandas UDF needs into a separate virtual environment, /opt/venv.
# Installing into the system Python instead clashes with packages EMR ships (an old numpy, the
# AWS CLI's dependencies). run_emr.sh points Spark at /opt/venv/bin/python on every node.
set -euxo pipefail

python3 --version
sudo python3 -m venv /opt/venv
sudo /opt/venv/bin/python -m pip install --quiet --upgrade pip
sudo /opt/venv/bin/python -m pip install --quiet "numpy>=1.23,<2" "pandas>=1.5,<2.1" "pyarrow>=10,<15" \
  "vaderSentiment==3.3.2"
/opt/venv/bin/python -c "import numpy, pandas, pyarrow, vaderSentiment; print('ok', numpy.__version__, pandas.__version__, pyarrow.__version__)"
