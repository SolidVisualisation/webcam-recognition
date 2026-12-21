#!/bin/bash
# Experimental lip reading helper. First run installs everything (about 1.5 GB)
# into this folder; later runs start straight away.
#   ./run.sh --list        show cameras
#   ./run.sh --camera 1    start with camera 1
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (Python installer)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x .venv/bin/python ]; then
  echo "Setting up Python and the libraries (first run only)…"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python torch torchvision torchaudio pytorch-lightning \
    sentencepiece av opencv-python scikit-image mediapipe gdown
fi

if [ ! -d auto_avsr ]; then
  echo "Downloading Auto-AVSR code…"
  curl -fsSL https://codeload.github.com/mpc001/auto_avsr/tar.gz/refs/heads/main | tar xz
  mv auto_avsr-main auto_avsr
fi

mkdir -p models
if [ ! -f models/face_landmarker.task ]; then
  curl -fL -o models/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
fi
if [ ! -f models/vsr.pth ]; then
  echo "Downloading the lip reading model (about 1 GB)…"
  # Best published model (20.3% word errors on LRS3), from the authors' Google Drive;
  # if that download is refused, the smaller-data model from their own server (36%).
  .venv/bin/gdown 1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_ -O models/vsr.pth \
    || curl -fL -o models/vsr.pth http://www.doc.ic.ac.uk/~pm4115/autoAVSR/vsr_trlrs3_base.pth
fi

exec .venv/bin/python lipread.py "$@"
