#!/usr/bin/env bash
set -euo pipefail
S=${1:?}
T=${2:?}
D=${3:?}
O=${4:-outputs/qwen3_8b_b16}
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.yaml model.student="$S" model.teacher="$T" data.path="$D" output_dir="$O" steps=100 block_size=16 denoise_step=16 training.lambda=1.0 training.correctness_gate=true training.candidate_top_k=16 training.teacher_temperature=0.5 training.save_every=50 verifier.chat=false
