# d-OPD: Future-Aware On-Policy Distillation for Block Diffusion Language Models

d-OPD transfers an autoregressive language model into a block diffusion language model through on-policy distillation. Autoregressive teachers predict each token from its left context, while block diffusion students can condition on visible tokens on both sides of a masked position. d-OPD closes this context mismatch by correcting the causal teacher distribution with information from the future tokens revealed inside each student block.

For every eligible masked position, d-OPD forms a candidate set from the teacher and student top-$K$ predictions. An autoregressive scorer substitutes each candidate at that position and evaluates the likelihood of the aligned future span. The resulting future-likelihood differences reweight the causal teacher distribution token by token. Training then minimizes the distillation loss against this corrected target on trajectories sampled from the current student.

The implementation contains three main components:

- On-policy block diffusion rollouts with their denoising trajectories preserved for training.
- Batched future scoring with shared prefix KV caches and bounded scorer memory.
- Correctness-gated correction for mathematics, science multiple choice, and executable Python tasks.

Correctness gating controls the future-aware correction only. A verified rollout uses the corrected teacher target at eligible masked positions. Other rollouts remain in the batch and use the standard causal teacher target. The code verifier supports PyTest functions, assertion lists, named function-call cases, and standard-input/standard-output cases. It runs up to three tests in an isolated Docker container with a three-second execution limit.

## Installation

```bash
bash setup_env.sh
python check_env.py
```

The training data and model checkpoints are not distributed in this repository.

## Student initialization

```bash
python prepare_student.py --source /path/to/Qwen3-8B --output /path/to/Qwen3-8B-a2d
```

The autoregressive teacher and scorer use the original dense Qwen3 checkpoint. The student uses the converted A2D checkpoint with the same vocabulary and initial weights.

## Training

The default launcher runs Qwen3-8B on eight GPUs for 100 optimization steps with block size 16, 16 denoising steps, hindsight $K=16$, correction strength $\lambda=1$, rollout temperature 1.0, and teacher and future-scorer temperature 0.5.

```bash
bash run_qwen3_8b_b16.sh \
  /path/to/Qwen3-8B-a2d \
  /path/to/Qwen3-8B \
  /path/to/train.json \
  outputs/qwen3_8b_b16
```

The training file is a JSON array or JSONL file. Each record contains a `prompt` or `question`, a `domain`, a `ground_truth_answer`, and `tests_json` for code examples. Method settings are defined in `configs/method.yaml`, the complete training configuration is in `configs/train.yaml`, and the training entry point is `train.py`.

## Repository structure

```text
dopd/core.py        future-aware teacher correction
dopd/scorer.py      batched aligned-future scoring
dopd/verifier.py    task-specific correctness verification
dopd/rollout.py     block diffusion rollout generation
dopd/trainer.py     distributed on-policy training
```
