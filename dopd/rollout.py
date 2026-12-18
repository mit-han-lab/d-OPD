import torch.distributed as dist
from dopd.data import format_prompt
from dopd.verifier import verify_many


def init_engine(c):
    from transformers import AutoTokenizer
    from dopd.modeling import _register_a2d_model_classes
    from dopd.mask_token_utils import ensure_diffusion_mask_token
    from dopd.jetengine.llm import LLM
    _register_a2d_model_classes()
    t = AutoTokenizer.from_pretrained(c.model.student, trust_remote_code=False)
    ensure_diffusion_mask_token(t)
    e = LLM(c.model.student, tensor_parallel_size=1, enforce_eager=True, mask_token_id=t.mask_token_id, pad_token_id=t.pad_token_id, block_length=c.block_size, copy_pad_embedding_to_mask=c.model.copy_pad_embedding_to_mask, gpu_memory_utilization=c.rollout.gpu_memory_utilization, max_model_len=c.rollout.max_prompt_tokens + c.rollout.max_tokens, max_num_batched_tokens=max(16384, c.rollout.max_prompt_tokens + c.rollout.max_tokens))
    return e, t


def generate(e, t, records, c, step):
    from dopd.jetengine.sampling_params import SamplingParams
    rank, world = dist.get_rank(), dist.get_world_size()
    p = [format_prompt(r, t, c) for r in records]
    if any(len(t.encode(s)) > c.rollout.max_prompt_tokens for s in p):
        raise ValueError('prompt too long')
    ids = list(range(rank, len(records), world))
    q = [SamplingParams(block_length=c.block_size, denoising_steps=c.denoise_step, max_tokens=c.rollout.max_tokens, temperature=c.rollout.temperature, topp=c.rollout.top_p, topk=c.rollout.top_k, remasking_strategy=c.rollout.remasking_strategy, dynamic_threshold=c.rollout.dynamic_threshold, response_aligned_blocks=c.rollout.response_aligned_blocks) for _ in ids]
    y = e.generate_streaming([p[i] for i in ids], q, max_active=c.rollout.max_active) if ids else []
    z = [None] * world
    dist.all_gather_object(z, list(zip(ids, y)))
    if rank:
        return None
    z = sorted(v for g in z for v in g)
    g = verify_many([(records[i], o['text']) for i, o in z], c.verifier)
    out = []
    for (i, o), (ok, status) in zip(z, g):
        m = o['first_unmask_times']
        if not m or len(m) != len(o['token_ids']):
            raise RuntimeError('invalid trajectory')
        out.append({'prompt': p[i], 'response': o['text'], 'step_map': m, 'reward': float(ok), 'hindsight_correctness': bool(ok), 'domain': records[i].get('domain', ''), 'verifier_status': status})
    return out
