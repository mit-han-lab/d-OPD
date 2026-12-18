from collections import deque
import torch
from torch.nn import functional as F
import numpy as np

from dopd.jetengine.config import Config
from dopd.jetengine.engine.sequence import Sequence, SequenceStatus, RunType
from dopd.jetengine.engine.block_manager import BlockManager
from dopd.jetengine.layers.sampler import sample_with_temperature_topk_topp, top_k_logits, top_p_logits


def _compute_probs(logits, temperature=1.0, top_k=0, top_p=1.0):


















    if not torch.isfinite(logits).all():
        num_bad = (~torch.isfinite(logits)).sum().item()
        import logging
        logging.getLogger(__name__).warning(
            f"[_compute_probs] non-finite logits: {num_bad} entries; clamping to finite"
        )
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
    probs_raw = F.softmax(logits, dim=-1)
    sampling_logits = logits
    if temperature == 0.0:

        sampling_logits = torch.where(
            sampling_logits >= sampling_logits.max(dim=-1, keepdim=True).values,
            sampling_logits, torch.full_like(sampling_logits, float('-inf')),
        )
    elif temperature != 1.0:
        sampling_logits = sampling_logits / temperature
    if top_k > 0:
        sampling_logits = top_k_logits(sampling_logits, top_k)
    if top_p < 1.0:
        sampling_logits = top_p_logits(sampling_logits, top_p)
    return F.softmax(sampling_logits, dim=-1), probs_raw


def _is_greedy_sampling(temperature=1.0, top_k=0):
    return float(temperature) == 0.0 or int(top_k) == 1


def _argmax_token(logits):
    if not torch.isfinite(logits).all():
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
    return torch.argmax(logits, dim=-1)


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.mask_token_id = config.mask_token_id
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.running: list[Sequence] = []

    def add(self, seq: Sequence):
        self.running.append(seq)

    def is_finished(self):
        return not self.running

    def schedule(self) -> tuple[list[Sequence], RunType] | tuple[None, None]:

        prefill_candidates = [s for s in self.running if s.status == SequenceStatus.WAITING]
        if prefill_candidates:
            prefill_batch = []

            for seq in prefill_candidates:

                if len(prefill_batch) < self.max_num_seqs and self.block_manager.can_allocate(seq):
                    self.block_manager.allocate(seq)
                    seq.status = SequenceStatus.PREFILLING
                    prefill_batch.append(seq)
            if prefill_batch:
                return prefill_batch, RunType.PREFILL

        denoise_candidates = [s for s in self.running if s.status == SequenceStatus.DENOISING or s.status == SequenceStatus.SAVING]
        if denoise_candidates:
            denoise_batch = []
            for seq in denoise_candidates:
                num_new_blocks = seq.num_new_blocks_needed(self.block_manager.block_size)
                if len(denoise_batch) < self.max_num_seqs and self.block_manager.can_append_blocks(num_new_blocks):
                    self.block_manager.append_blocks(seq, num_new_blocks)
                    denoise_batch.append(seq)
            if denoise_batch:
                return denoise_batch, RunType.DENOISE

        return None, None

    def postprocess(self, seqs: list[Sequence], logits: torch.Tensor, run_type: RunType):
        if run_type == RunType.PREFILL:
            for seq in seqs:
                seq.num_cached_tokens = seq.num_prefill_tokens
                seq.status = SequenceStatus.DENOISING

        elif run_type == RunType.DENOISE:
            start_idx = 0
            if self.consistent_sampling_params:
                probs, probs_raw = _compute_probs(logits, temperature=seqs[0].temperature, top_k=seqs[0].top_k, top_p=seqs[0].top_p)
                greedy_sampling = _is_greedy_sampling(seqs[0].temperature, seqs[0].top_k)
            for seq in seqs:

                if seq.status == SequenceStatus.DENOISING:
                    block_len = seq.block_length
                    logits_slice = logits[start_idx : start_idx + block_len]
                    if not self.consistent_sampling_params:
                        probs, probs_raw = _compute_probs(logits_slice, temperature=seq.temperature, top_k=seq.top_k, top_p=seq.top_p)
                        if _is_greedy_sampling(seq.temperature, seq.top_k):
                            seq_x0 = _argmax_token(logits_slice)
                        else:
                            seq_x0 = torch.multinomial(
                                probs,
                                num_samples=1,
                                generator=seq.sampling_generator(logits.device),
                            ).squeeze(-1)
                        seq_x0_p = torch.gather(probs_raw, -1, seq_x0.unsqueeze(-1)).squeeze(-1)
                    else:
                        if greedy_sampling:
                            seq_x0 = _argmax_token(logits_slice)
                        else:
                            seq_x0 = torch.multinomial(
                                probs[start_idx : start_idx + block_len],
                                num_samples=1,
                                generator=seq.sampling_generator(logits.device),
                            ).squeeze(-1)
                        seq_x0_p = torch.gather(probs_raw[start_idx : start_idx + block_len], -1, seq_x0.unsqueeze(-1)).squeeze(-1)

                    current_block_tensor = torch.tensor(seq.intermediate_block_tokens, device=logits.device)
                    mask_index = (current_block_tensor == self.mask_token_id)
                    num_to_transfer = seq.num_transfer_tokens_per_step[seq.current_denoising_step]

                    transfer_index = torch.zeros_like(seq_x0, dtype=torch.bool)

                    if seq.remasking_strategy == 'sequential':
                        if mask_index.any():
                            first_mask_pos = mask_index.nonzero(as_tuple=True)[0].min().item()
                            end_pos = min(first_mask_pos + num_to_transfer, block_len)
                            transfer_index[first_mask_pos:end_pos] = True

                    elif 'low_confidence_static' in seq.remasking_strategy:
                        confidence = torch.where(mask_index, seq_x0_p, -np.inf)

                        _, top_indices = torch.topk(confidence, num_to_transfer)
                        transfer_index[top_indices] = True

                    elif 'low_confidence_dynamic' in seq.remasking_strategy:
                        confidence = torch.where(mask_index, seq_x0_p, -np.inf)
                        transfer_index = torch.where(confidence > seq.dynamic_threshold, True, False)
                        if sum(transfer_index) < num_to_transfer:
                            _, top_indices = torch.topk(confidence, num_to_transfer)
                            transfer_index[top_indices] = True
                        num_to_transfer = transfer_index.sum().item() if transfer_index.sum().item() > 0 else num_to_transfer
                    elif 'entropy_bounded' in seq.remasking_strategy:
                        block_probs = probs[start_idx : start_idx + block_len]
                        P = block_probs[mask_index]
                        eps = 1e-12
                        entropies = -(P.clamp_min(eps) * (P.clamp_min(eps)).log()).sum(dim=-1)
                        ent_sorted, order = torch.sort(entropies, dim=0, descending=False)
                        cumsum = torch.cumsum(ent_sorted, dim=0)
                        k = torch.searchsorted(cumsum, torch.tensor(seq.eb_threshold, device=P.device), right=False).item()
                        if k == 0:
                            k = 1

                        selected_token_indices = mask_index.nonzero(as_tuple=True)[0][order[:k]]

                        transfer_index[selected_token_indices] = True
                        num_to_transfer = k


                    new_block_list = current_block_tensor.tolist()
                    accepted_tokens = seq_x0[transfer_index].tolist()
                    original_indices = transfer_index.nonzero(as_tuple=True)[0].tolist()






                    if seq.block_first_unmask_steps is None or len(seq.block_first_unmask_steps) != block_len:
                        seq.block_first_unmask_steps = [0] * block_len
                    first_time_global = seq.global_denoising_step + 1
                    for idx in original_indices:
                        if seq.block_first_unmask_steps[idx] == 0:
                            seq.block_first_unmask_steps[idx] = first_time_global





                    for idx, token in zip(original_indices, accepted_tokens):
                        new_block_list[idx] = token
                    seq.intermediate_block_tokens = new_block_list

                    seq.current_denoising_step += 1
                    seq.global_denoising_step += 1


                    is_fully_denoised = (self.mask_token_id not in seq.intermediate_block_tokens) or \
                                        (seq.current_denoising_step >= seq.denoising_steps)

                    if is_fully_denoised:

                        seq.status = SequenceStatus.FINISHED if seq.is_finished else SequenceStatus.SAVING
                    seq.num_to_transfer = num_to_transfer

                elif seq.status == SequenceStatus.SAVING:

                    seq.commit_block(seq.intermediate_block_tokens)
                    seq.num_to_transfer = 0
                    if not seq.is_finished:
                        seq.start_new_block()

                start_idx += seq.block_length


        finished_seqs = [seq for seq in self.running if seq.is_finished]
        self.running = [seq for seq in self.running if not seq.is_finished]
        for seq in finished_seqs:
            self.block_manager.deallocate(seq)
