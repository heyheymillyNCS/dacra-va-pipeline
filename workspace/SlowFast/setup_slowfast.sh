#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/bin/python3"

echo "Installing SlowFast runtime dependencies..."
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"

echo
echo "Done. Run the demo with:"
echo "  cd '$ROOT_DIR' && $PYTHON run_slowfast_demo.py --video ../datasets/moderate-crowds/26920-361107878.mp4"