#!/usr/bin/env bash
set -euo pipefail

# setup_yolov11.sh
# Interactive helper to install PyTorch + Ultralytics and download YOLOv11 weights.
# It tries to detect GPUs via nvidia-smi; if none found, it installs CPU-only torch.

WORKDIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_URL=""
MODEL_NAME="yolov11m.pt"

usage(){
  cat <<EOF
Usage: $0 [--model-url URL] [--model-name NAME]
Installs torch+ultralytics and optionally downloads YOLOv11 weights into the workspace.

Options:
  --model-url URL    : direct URL to YOLOv11 weights to download
  --model-name NAME  : filename to save weights as (default: yolov11m.pt)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-url) MODEL_URL="$2"; shift 2;;
    --model-name) MODEL_NAME="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

echo "Working directory: $WORKDIR"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected NVIDIA GPU (nvidia-smi available)."
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  echo "Choose CUDA tag for PyTorch wheels (examples: cu118, cu121)."
  read -rp "Enter CUDA tag (leave empty for cu118): " CUDATAG || true
  CUDATAG=${CUDATAG:-cu118}
  echo "Installing torch for ${CUDATAG} and ultralytics..."
  python3 -m pip install --upgrade pip
  python3 -m pip install --upgrade "torch" torchvision --index-url "https://download.pytorch.org/whl/${CUDATAG}"
else
  echo "No nvidia-smi found — installing CPU-only PyTorch wheel and ultralytics."
  python3 -m pip install --upgrade pip
  python3 -m pip install --upgrade "torch" torchvision --index-url https://download.pytorch.org/whl/cpu
fi

echo "Installing ultralytics..."
# Keep torch/torchvision pair stable; install ultralytics without forcing dependency resolver to change torch.
python3 -m pip install --upgrade ultralytics --no-deps

if [[ -n "$MODEL_URL" ]]; then
  echo "Downloading YOLOv11 weights from $MODEL_URL -> $WORKDIR/$MODEL_NAME"
  if command -v wget >/dev/null 2>&1; then
    wget -O "$WORKDIR/$MODEL_NAME" "$MODEL_URL"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "$WORKDIR/$MODEL_NAME" "$MODEL_URL"
  else
    echo "Neither wget nor curl found. Please download the weights manually and place them at $WORKDIR/$MODEL_NAME"
    exit 1
  fi
  echo "Downloaded to $WORKDIR/$MODEL_NAME"
else
  echo "No model URL provided. To download weights, re-run with --model-url <URL> or set MODEL_PATH environment variable to an existing weights file." 
fi

echo "Done. To use YOLOv11 weights set MODEL_PATH to $WORKDIR/$MODEL_NAME or place weights there."
