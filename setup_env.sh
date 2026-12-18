#!/usr/bin/env bash
set -euo pipefail
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
docker build -t dopd-verifier:latest .
