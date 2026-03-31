# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
from typing import Iterable, Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits, masked_mean
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outpus_and_unpad
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F

from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis

__all__ = ['DataParallelPPOActor']


class DataParallelPPOActor(BasePPOActor):

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'Actor use_remove_padding={self.use_remove_padding}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get('use_torch_compile', True)  #  use torch compile by default
            else verl_F.entropy_from_logits)

    def _forward_micro_batch(self, micro_batch, temperature) -> dict:
        """
        Returns:
            dict with keys:
                log_probs:        (bs, response_len)
                entropys:         (bs, response_len)
                log_probs_others: (bs, response_len, K) or None  — only when positive_transform
                yprimes:          (bs, response_len, K) or None  — only when positive_transform
        """
        positive_transform = bool(self.config.get('positive_transform', False))
        num_yprimes = max(1, int(self.config.get('positive_transform_num_yprimes', 1)))

        response_length = micro_batch['responses'].size(-1)
        multi_modal_inputs = {}
        if 'multi_modal_inputs' in micro_batch:
            for key in micro_batch['multi_modal_inputs'][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch['multi_modal_inputs']],
                                                    dim=0)

        log_probs_others = None
        yprimes = None

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            input_ids = micro_batch['input_ids']
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch['attention_mask']
            position_ids = micro_batch['position_ids']
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1),
                                                           attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."),
                                                          indices).transpose(0, 1).unsqueeze(
                                                              1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                                                          indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # mask for logits positions that predict response tokens (needed for positive transform)
                if positive_transform:
                    response_mask_2d = attention_mask[:, -response_length:]  # [B, R]
                    response_logit_mask_full = torch.zeros(
                        batch_size, seqlen, device=attention_mask.device, dtype=torch.bool
                    )
                    response_logit_mask_full[:, -response_length - 1:-1] = response_mask_2d.bool()
                    response_logit_mask_rmpad = index_first_axis(
                        rearrange(response_logit_mask_full.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).squeeze(-1)  # [total_nnz] bool

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, \
                                                                                                position_ids_rmpad, \
                                                                                                sp_size=self.ulysses_sequence_parallel_size)
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(input_ids_rmpad_rolled, None,
                                                                                self.ulysses_sequence_parallel_size)
                    if positive_transform:
                        response_logit_mask_rmpad, _, _ = ulysses_pad_and_slice_inputs(
                            response_logit_mask_rmpad.unsqueeze(0), None, self.ulysses_sequence_parallel_size
                        )
                        response_logit_mask_rmpad = response_logit_mask_rmpad.squeeze(0).bool()

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.actor_module(input_ids=input_ids_rmpad,
                                           attention_mask=None,
                                           position_ids=position_ids_rmpad,
                                           **multi_modal_inputs,
                                           use_cache=False)  # prevent model thinks we are generating
                logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)

                logits_rmpad.div_(temperature)

                # compute entropy
                entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                log_probs_rmpad = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

                # positive transform: sample or reuse y' at response positions
                if positive_transform:
                    logits_resp = logits_rmpad[response_logit_mask_rmpad]       # [Nresp, V]
                    y_resp = input_ids_rmpad_rolled[response_logit_mask_rmpad]  # [Nresp]
                    V = logits_resp.size(-1)

                    if V > 1 and logits_resp.numel() > 0:
                        if 'yprimes' in micro_batch:
                            # reuse yprimes stored during rollout: [B, R] or [B, R, K]
                            yprimes_br = micro_batch['yprimes'].to(device=input_ids.device, dtype=torch.long)
                            if yprimes_br.ndim == 2:
                                yprimes_br = yprimes_br.unsqueeze(-1)
                            K = yprimes_br.size(-1)
                            yprime_pred_full = torch.zeros(
                                batch_size, seqlen, K, device=input_ids.device, dtype=torch.long
                            )
                            yprime_pred_full[:, -response_length - 1:-1, :] = yprimes_br
                            yprime_pred_rmpad = index_first_axis(
                                rearrange(yprime_pred_full, "b s k -> (b s) k"), indices
                            )  # [total_nnz, K]
                            if self.use_ulysses_sp:
                                yprime_pred_rmpad, _, _ = ulysses_pad_and_slice_inputs(
                                    yprime_pred_rmpad.unsqueeze(0), None, self.ulysses_sequence_parallel_size
                                )
                                yprime_pred_rmpad = yprime_pred_rmpad.squeeze(0)
                            yprime_resp = yprime_pred_rmpad[response_logit_mask_rmpad]  # [Nresp, K]
                        else:
                            probs = torch.softmax(logits_resp.float(), dim=-1)  # [Nresp, V]
                            probs.scatter_(1, y_resp.unsqueeze(1), 0.0)
                            denom = probs.sum(dim=-1, keepdim=True)
                            bad = denom.squeeze(-1) <= 0.0
                            if bad.any():
                                probs[bad] = 1.0 / V
                                probs[bad].scatter_(1, y_resp[bad].unsqueeze(1), 0.0)
                                denom = probs[bad].sum(dim=-1, keepdim=True)
                                probs[bad] = probs[bad] / denom.clamp_min(1e-12)
                            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            print("probs shape:", probs.shape)
                            print("probs dtype:", probs.dtype)
                            print("probs min/max:", probs.min().item(), probs.max().item())
                            print("has nan:", torch.isnan(probs).any().item())
                            print("has inf:", torch.isinf(probs).any().item())
                            print("num negative:", (probs < 0).sum().item())

                            row_sums = probs.sum(dim=-1)
                            print("row_sums min/max:", row_sums.min().item(), row_sums.max().item())
                            print("num zero rows:", (row_sums == 0).sum().item())
                            print("num nonfinite rows:", (~torch.isfinite(row_sums)).sum().item())
                            yprime_resp = torch.multinomial(
                                probs, num_samples=num_yprimes, replacement=True
                            ).to(dtype=torch.long)  # [Nresp, K]

                        Nresp, K = yprime_resp.shape[0], yprime_resp.shape[-1]
                        logits_resp_expanded = logits_resp.unsqueeze(1).expand(Nresp, K, V).reshape(-1, V)
                        logp_other_resp = logprobs_from_logits(
                            logits=logits_resp_expanded, labels=yprime_resp.reshape(-1)
                        ).view(Nresp, K)  # [Nresp, K]
                    else:
                        K = num_yprimes
                        yprime_resp = y_resp.unsqueeze(-1).expand(-1, K).clone()
                        logp_other_resp = torch.zeros(
                            (yprime_resp.shape[0], K), device=logits_rmpad.device, dtype=log_probs_rmpad.dtype
                        )

                    nnz = logits_rmpad.size(0)
                    K = yprime_resp.size(-1)
                    logp_other_rmpad = log_probs_rmpad.new_zeros((nnz, K))
                    yprime_rmpad = input_ids_rmpad_rolled.new_zeros((nnz, K), dtype=torch.long)
                    logp_other_rmpad[response_logit_mask_rmpad] = logp_other_resp
                    yprime_rmpad[response_logit_mask_rmpad] = yprime_resp

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs_rmpad = gather_outpus_and_unpad(log_probs_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    entropy_rmpad = gather_outpus_and_unpad(entropy_rmpad,
                                                            gather_dim=0,
                                                            unpad_dim=0,
                                                            padding_size=pad_size)
                    if positive_transform:
                        logp_other_rmpad = gather_outpus_and_unpad(
                            logp_other_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        yprime_rmpad = gather_outpus_and_unpad(
                            yprime_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                # pad back to (bsz, seqlen)
                full_entropy = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1),
                                         indices=indices,
                                         batch=batch_size,
                                         seqlen=seqlen)
                full_log_probs = pad_input(hidden_states=log_probs_rmpad.unsqueeze(-1),
                                           indices=indices,
                                           batch=batch_size,
                                           seqlen=seqlen)

                # only return response part:
                entropy = full_entropy.squeeze(-1)[:, -response_length - 1:-1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1:-1]  # (bsz, response_length)

                if positive_transform:
                    full_logp_other = pad_input(
                        hidden_states=logp_other_rmpad, indices=indices, batch=batch_size, seqlen=seqlen
                    )
                    full_yprime = pad_input(
                        hidden_states=yprime_rmpad, indices=indices, batch=batch_size, seqlen=seqlen
                    )
                    log_probs_others = full_logp_other[:, -response_length - 1:-1, :]  # [B, R, K]
                    yprimes = full_yprime[:, -response_length - 1:-1, :]               # [B, R, K]

            else:  # not using rmpad and no ulysses sp
                output = self.actor_module(input_ids=input_ids,
                                           attention_mask=attention_mask,
                                           position_ids=position_ids,
                                           **multi_modal_inputs,
                                           use_cache=False)  # prevent model thinks we are generating
                logits = output.logits
                logits.div_(temperature)
                logits = logits[:, -response_length - 1:-1, :]  # (bsz, response_length, vocab_size)
                log_probs = logprobs_from_logits(logits, micro_batch['responses'])
                entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

                if positive_transform:
                    y = micro_batch['responses']  # [B, R]
                    B, R, V = logits.shape

                    if 'yprimes' in micro_batch:
                        yprimes = micro_batch['yprimes'].to(device=logits.device, dtype=y.dtype)
                        if yprimes.ndim == 2:
                            yprimes = yprimes.unsqueeze(-1)
                    else:
                        if V > 1:
                            probs = torch.softmax(logits.float(), dim=-1)  # [B, R, V]
                            probs.scatter_(-1, y.unsqueeze(-1), 0.0)
                            denom = probs.sum(dim=-1, keepdim=True)
                            bad = denom.squeeze(-1) <= 0.0
                            if bad.any():
                                probs[bad] = 1.0 / V
                                probs[bad].scatter_(-1, y[bad].unsqueeze(-1), 0.0)
                                denom = probs[bad].sum(dim=-1, keepdim=True)
                                probs[bad] = probs[bad] / denom.clamp_min(1e-12)
                            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            yprimes = torch.multinomial(
                                probs.view(-1, V), num_samples=num_yprimes, replacement=True
                            ).view(B, R, num_yprimes).to(dtype=y.dtype)
                        else:
                            yprimes = y.unsqueeze(-1).expand(B, R, num_yprimes).clone()

                    K = yprimes.size(-1)
                    logits_expanded = logits.unsqueeze(2).expand(B, R, K, V).reshape(-1, V)
                    log_probs_others = logprobs_from_logits(
                        logits_expanded, yprimes.reshape(-1)
                    ).view(B, R, K)

            # squeeze K=1 dim so tensors are [B, R] when num_yprimes==1
            if positive_transform and log_probs_others is not None and log_probs_others.dim() == 3 and log_probs_others.size(-1) == 1:
                log_probs_others = log_probs_others.squeeze(-1)
                yprimes = yprimes.squeeze(-1)

            return {
                'log_probs': log_probs,
                'entropys': entropy,
                'log_probs_others': log_probs_others,
                'yprimes': yprimes,
            }

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    def compute_log_prob(self, data: DataProto) -> dict:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids.

        Returns:
            dict with keys:
                log_probs: [B, R]
                log_probs_others: [B, R] or [B, R, K]  (only when positive_transform is enabled)
                yprimes: [B, R] or [B, R, K]           (only when positive_transform is enabled)
        """
        positive_transform = bool(self.config.get('positive_transform', False))

        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids']
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        log_probs_others_lst = []
        yprimes_lst = []

        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}

            with torch.no_grad():
                outputs = self._forward_micro_batch(micro_batch, temperature=temperature)
            log_probs_lst.append(outputs['log_probs'])
            if positive_transform and outputs['log_probs_others'] is not None:
                log_probs_others_lst.append(outputs['log_probs_others'].detach().to('cpu'))
                yprimes_lst.append(outputs['yprimes'].detach().to('cpu'))

        log_probs = torch.concat(log_probs_lst, dim=0)

        if positive_transform and log_probs_others_lst:
            log_probs_others = torch.concat(log_probs_others_lst, dim=0)
            yprimes_out = torch.concat(yprimes_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if positive_transform and log_probs_others_lst:
                log_probs_others = log_probs_others[revert_indices.to('cpu')]
                yprimes_out = yprimes_out[revert_indices.to('cpu')]

        result = {'log_probs': log_probs}
        if positive_transform and log_probs_others_lst:
            result['log_probs_others'] = log_probs_others
            result['yprimes'] = yprimes_out
        return result

    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        positive_transform = bool(self.config.get('positive_transform', False))

        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids', 'old_log_probs', 'advantages']
        if self.config.mask_tool_output or self.config.mask_void_turns:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')
        if positive_transform:
            select_keys.append('old_log_prob_others')
            select_keys.append('yprimes')
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(torch.cuda.current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(torch.cuda.current_device())  # actor device is cpu when using offload
                    responses = data['responses']
                    response_length = responses.size(1)
                    attention_mask = data['attention_mask']
                    if self.config.mask_tool_output or self.config.mask_void_turns:
                        response_mask = data["loss_mask"]
                    else:
                        response_mask = attention_mask[:, -response_length:]
                    old_log_prob = data['old_log_probs']
                    advantages = data['advantages']

                    clip_ratio_high = self.config.clip_ratio_high
                    clip_ratio_low = self.config.clip_ratio_low
                    entropy_coeff = self.config.entropy_coeff
                    clip_ratio_c = self.config.get('clip_ratio_c', 3.0)

                    # all return: (bsz, response_length)
                    fwd_outputs = self._forward_micro_batch(micro_batch=data, temperature=temperature)
                    log_prob = fwd_outputs['log_probs']
                    entropy = fwd_outputs['entropys']

                    if positive_transform:
                        old_log_prob_other = data['old_log_prob_others'].to(log_prob.device, non_blocking=True)
                        log_prob_other = fwd_outputs['log_probs_others']
                        pg_loss, pg_clipfrac, w_clipfrac, ppo_kl = core_algos.compute_policy_loss_positive_negative_trans(
                            old_log_prob_y=old_log_prob,
                            log_prob_y=log_prob,
                            old_log_prob_other=old_log_prob_other,
                            log_prob_other=log_prob_other,
                            advantages=advantages,
                            eos_mask=response_mask,
                            cliprange=clip_ratio_high,
                        )
                        pg_clipfrac_lower = torch.tensor(0.0)
                    else:
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = core_algos.compute_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            eos_mask=response_mask,
                            cliprange_high=clip_ratio_high,
                            cliprange_low=clip_ratio_low,
                            clip_ratio_c=clip_ratio_c)

                    # compute entropy loss from entropy
                    entropy_loss = verl_F.masked_mean(entropy, response_mask)

                    # compute policy loss
                    policy_loss = pg_loss - entropy_loss * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = data['ref_log_prob']
                        # compute kl loss
                        kld = core_algos.kl_penalty(logprob=log_prob,
                                                    ref_logprob=ref_log_prob,
                                                    kl_penalty=self.config.kl_loss_type)
                        kl_loss = masked_mean(kld, response_mask)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics['actor/kl_loss'] = kl_loss.detach().item()
                        metrics['actor/kl_coef'] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    step_metrics = {
                        'actor/entropy_loss': entropy_loss.detach().item(),
                        'actor/pg_loss': pg_loss.detach().item(),
                        'actor/pg_clipfrac': pg_clipfrac.detach().item(),
                        'actor/ppo_kl': ppo_kl.detach().item(),
                        'actor/pg_clipfrac_lower': pg_clipfrac_lower.detach().item(),
                    }
                    if positive_transform:
                        step_metrics['actor/w_clipfrac'] = w_clipfrac.detach().item()
                    append_to_dict(metrics, step_metrics)

                grad_norm = self._optimizer_step()
                data = {'actor/grad_norm': grad_norm.detach().item()}
            append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
