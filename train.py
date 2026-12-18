import argparse
import json
import math
import os
from pathlib import Path
from omegaconf import OmegaConf
from dopd.config import load_config, training_config
from dopd.data import load_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train.yaml')
    parser.add_argument('--check-config', action='store_true')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.check_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    records = load_records(cfg.data.path)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    chunk_size = cfg.rollout.prompts_per_step
    effective_batch = world * cfg.training.batch_size_per_gpu * cfg.training.gradient_accumulation_steps
    if chunk_size % effective_batch:
        raise ValueError('rollout.prompts_per_step must be divisible by the global effective batch size')
    if len(records) < chunk_size:
        raise ValueError('Training data must contain at least rollout.prompts_per_step records')
    out = Path(cfg.output_dir).resolve()
    if (out / 'ckpt').exists():
        raise FileExistsError(f'{out} already contains checkpoints; use a new output_dir')
    total_steps = min(math.ceil(len(records) / chunk_size) * cfg.data.epochs, cfg.steps) if cfg.steps else math.ceil(len(records) / chunk_size) * cfg.data.epochs
    config = training_config(cfg, total_steps)
    for model_path in (cfg.model.student, cfg.model.teacher):
        if not Path(model_path).is_dir():
            raise ValueError(f'Use a local model directory: {model_path}')
    student_config = json.loads((Path(cfg.model.student) / 'config.json').read_text())
    teacher_config = json.loads((Path(cfg.model.teacher) / 'config.json').read_text())
    if student_config.get('model_type') != 'a2d-qwen3' or teacher_config.get('model_type') != 'qwen3':
        raise ValueError('This minimal release supports dense a2d-qwen3 students and Qwen3 AR teachers')
    if student_config['vocab_size'] != teacher_config['vocab_size']:
        raise ValueError('Student and teacher must share the same vocabulary and token IDs')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if cfg.wandb.enabled:
        import wandb
        if rank == 0:
            config.wandb.run_id = cfg.wandb.run_id or wandb.util.generate_id()
            os.environ['WANDB_NAME'] = cfg.wandb.run_name
    import torch
    import torch.distributed as dist
    from dopd.trainer import init_training, train_one_step
    from dopd.rollout import init_engine, generate
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    state = init_training(config)
    engine, tokenizer = init_engine(cfg)
    if rank == 0:
        (out / 'temp_data').mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / 'public_config.yaml')
    dist.barrier()
    step = 0
    for epoch in range(cfg.data.epochs):
        for offset in range(0, len(records), chunk_size):
            step += 1
            if step > total_steps:
                break
            chunk = records[offset:offset + chunk_size]
            chunk += records[:chunk_size - len(chunk)]
            config.experiment.current_epoch = step
            if rank == 0:
                print(f'd-OPD step {step}/{total_steps}: rollout', flush=True)
            rows = generate(engine, tokenizer, chunk, cfg, step)
            if rank == 0:
                with (out / 'temp_data/rollouts.json').open('w') as handle:
                    json.dump(rows, handle, ensure_ascii=False)
            dist.barrier()
            engine.sleep()
            torch.cuda.empty_cache()
            train_one_step(state, config)
            dist.barrier()
            if step < total_steps:
                engine.wake_up_from_path(str(out / 'ckpt/optimized'))
        if step >= total_steps:
            break
    state['accelerator'].end_training()
    if rank == 0:
        print(f'Finished {total_steps} steps; final checkpoint: {out / "ckpt/optimized"}', flush=True)


if __name__ == '__main__':
    main()
