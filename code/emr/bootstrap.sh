#!/bin/bash
# EMR bootstrap action: runs on every node (primary and core) before Spark starts.
# Installs the Python packages the pandas UDF needs on the workers.
set -euxo pipefail

python3 --version
python3 -m pip --version || sudo dnf install -y python3-pip
python3 -m pip list 2>/dev/null | grep -i -E "^(numpy|pandas|pyarrow) " || true

# The system numpy is too old for current pandas wheels ("numpy.dtype size changed"), so it is
# upgraded, but kept below 2. python-dateutil is capped because the AWS CLI on the node needs <=2.9.
sudo python3 -m pip install --upgrade "numpy>=1.23,<2" "pandas>=1.5,<2.1" "pyarrow>=10,<15" \
  "python-dateutil>=2.8.2,<=2.9.0" "vaderSentiment==3.3.2"
aws --version
python3 -c "import numpy, pandas, pyarrow, vaderSentiment; print('ok', numpy.__version__, pandas.__version__, pyarrow.__version__)"
