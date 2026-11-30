#!/usr/bin/env bash
# Start the three local services (POSIX). The Rapfi engine binary itself is
# Windows-oriented; see README.md for details.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"

if [[ -f server/resnet18_distill.py ]]; then
  "$PY" server/resnet18_distill.py &
fi
if [[ -f server/rapfi_official_trainer.py ]]; then
  "$PY" server/rapfi_official_trainer.py &
fi

exec "$PY" server/rapfi_bridge.py --no-browser
