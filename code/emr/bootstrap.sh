#!/bin/bash
# EMR bootstrap action: runs on every node (primary and core) before Spark starts.
# Installs the Python packages the pandas UDF needs on the workers.
set -euxo pipefail

python3 -m pip --version || sudo dnf install -y python3-pip
sudo python3 -m pip install --quiet "vaderSentiment==3.3.2" "pandas>=1.5,<2.1" "pyarrow>=10,<15"
python3 -c "import vaderSentiment, pandas, pyarrow; print('ok', pandas.__version__, pyarrow.__version__)"
