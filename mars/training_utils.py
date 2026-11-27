from __future__ import annotations

import contextlib
import math
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

import util.misc as misc
import util.lr_sched as lr_sched

from mars.losses import (
    _vids_to_tensor,
    diversity_loss_alpha_ortho,
    diversity_loss_cosine,
    hardneg_slot_loss,
    multi_positive_infonce,
    slot_score,
)
from mars.model import (
    ACTIVE_SLOTS,
    _concat_slots,
    _split_slots,
    _stack_slots,
    get_slot_embs,
    get_slot_offsets,
)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def train_one_epoch(model, data_loader, optimizer, device, epoch,
                    loss_scaler, slot_ids, args, global_step=0,
                    ws_modules=None, beta_logits=None,
                    nce_scale_logits=None):
    if dist.is_initialized():
        dist.barrier()
    model.train()

    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        "lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    for name in ("loss_nce", "loss_div", "loss_hn", "total"):
        metric_logger.add_meter(
            name, misc.SmoothedValue(window_size=1, fmt="{value:.4f}")
        )
    metric_logger.update(lr=0, loss_nce=0, loss_div=0, loss_hn=0, total=0)

    temperature = args.temperature
    lambda_div = args.lambda_div
    lambda_hn = args.lambda_hn
    accum_iter = args.accum_iter
    multi_positive = bool(getattr(args, "multi_positive", False))
    header = f"Epoch [{epoch}]"
    print_freq = max(1, int(len(data_loader) / 4))
    optimizer.zero_grad()

    unwrapped_model = model.module if hasattr(model, "module") else model

    def extract_video_slot_embs(video_inputs, v_inputs, v_masks):
        cur_bs = len(video_inputs)
        (_, _, v_attn_msk, _, v_embeds, _
         ) = unwrapped_model.prepare_inputs_labels_for_multimodal(
            v_inputs, None, v_masks, None, None,
            video_inputs, ["video"] * cur_bs,
            image_sizes=[(448, 448)] * cur_bs,
            video_feature=True, tvg=False, cpn=False,
        )
        v_out = model(
            inputs_embeds=v_embeds, attention_mask=v_attn_msk,
            output_hidden_states=True, return_dict=True,
        )
        offsets = get_slot_offsets(v_inputs, v_masks, slot_ids, device)
        slot_dict = get_slot_embs(
            v_out.hidden_states, v_attn_msk, offsets, device
        )
        return slot_dict, v_attn_msk

    def extract_text_slot_embs(t_inputs, t_masks):
        t_out = model(
            input_ids=t_inputs, attention_mask=t_masks,
            output_hidden_states=True, return_dict=True,
        )
        offsets = get_slot_offsets(t_inputs, t_masks, slot_ids, device)
        return get_slot_embs(
            t_out.hidden_states, t_masks, offsets, device
        )

    cached_v_concat, cached_t_concat = [], []
    cached_vid_ids = []
    cached_data = []

    for data_iter_step, data in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        step = global_step + data_iter_step

        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        # Phase 1: no-grad forward, cache the embeddings.
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                bs = len(data["video"])
                v_inputs = data["video_prompt_ids"].to(device, non_blocking=True)
                v_masks = data["video_prompt_masks"].to(device, non_blocking=True)
                t_inputs = data["text_prompt_ids"].to(device, non_blocking=True)
                t_masks = data["text_prompt_masks"].to(device, non_blocking=True)
                videos = [v.to(device, non_blocking=True)
                          for v in data["video"]]

                v_slot_embs, _ = extract_video_slot_embs(
                    videos, v_inputs, v_masks
                )
                v_concat = _concat_slots(v_slot_embs)

                t_slot_embs = extract_text_slot_embs(t_inputs, t_masks)
                t_concat = _concat_slots(t_slot_embs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        cached_v_concat.append(v_concat.detach())
        cached_t_concat.append(t_concat.detach())
        cached_data.append({
            "video": data["video"],
            "v_inputs": data["video_prompt_ids"],
            "v_masks": data["video_prompt_masks"],
            "t_inputs": data["text_prompt_ids"],
            "t_masks": data["text_prompt_masks"],
            "bs": bs,
        })
        if multi_positive:
            cached_vid_ids.append(_vids_to_tensor(data["vid"], device))

        is_accum = (
            ((data_iter_step + 1) % accum_iter == 0)
            or ((data_iter_step + 1) == len(data_loader))
        )
        if not is_accum:
            continue

        # Phase 2: loss on the gathered embeddings.
        local_v_concat = torch.cat(cached_v_concat, dim=0).requires_grad_(True)
        local_t_concat = torch.cat(cached_t_concat, dim=0).requires_grad_(True)

        if dist.is_initialized() and dist.get_world_size() > 1:
            ws = dist.get_world_size()
            rank = dist.get_rank()

            def _gather(x):
                buf = [torch.zeros_like(x) for _ in range(ws)]
                dist.all_gather(buf, x.detach().contiguous())
                buf[rank] = x
                return torch.cat(buf, dim=0)

            all_v_concat = _gather(local_v_concat)
            all_t_concat = _gather(local_t_concat)

            if multi_positive:
                local_vid_ids = torch.cat(cached_vid_ids, dim=0)
                vid_buf = [torch.zeros_like(local_vid_ids) for _ in range(ws)]
                dist.all_gather(vid_buf, local_vid_ids.contiguous())
                all_vid_ids = torch.cat(vid_buf, dim=0)
        else:
            all_v_concat = local_v_concat
            all_t_concat = local_t_concat
            if multi_positive:
                all_vid_ids = torch.cat(cached_vid_ids, dim=0)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            all_v_slots = _split_slots(all_v_concat)
            all_t_slots = _split_slots(all_t_concat)
            v_stack = _stack_slots(all_v_slots)                  # [B, M, D]
            t_stack = _stack_slots(all_t_slots)                  # [B, M, D]
            total_bs = all_v_concat.size(0)
            labels = torch.arange(total_bs, device=device)

            if multi_positive:
                pos_mask = all_vid_ids.unsqueeze(0).eq(
                    all_vid_ids.unsqueeze(1)
                )                                        # [B, B] bool
            else:
                pos_mask = None

            S, S_per_token, beta = slot_score(
                v_stack, t_stack,
                beta_logits=beta_logits if args.beta_learnable else None,
                nce_scale_logits=nce_scale_logits,
            )

            if multi_positive:
                loss_nce = multi_positive_infonce(S, pos_mask, temperature)
            else:
                # Same as multi_positive_infonce with an identity mask, but kept as
                # F.cross_entropy so the loss stays bit-identical to earlier runs.
                loss_nce = 0.5 * (
                    F.cross_entropy(S / temperature, labels)
                    + F.cross_entropy(S.t() / temperature, labels)
                )

            if args.div_kind == "cosine":
                loss_div = diversity_loss_cosine(v_stack, t_stack)
            elif args.div_kind == "alpha_ortho":
                loss_div = diversity_loss_alpha_ortho(ws_modules)
            else:
                raise ValueError(f"unknown --div_kind {args.div_kind}")

            if lambda_hn > 0.0 and args.M > 1:
                loss_hn, hn_stats = hardneg_slot_loss(
                    S, S_per_token, pos_mask,
                    margin=args.hn_margin,
                    topk=args.hn_topk,
                )
            else:
                loss_hn = S.new_zeros(())
                hn_stats = None

            total_loss = (
                loss_nce
                + lambda_div * loss_div
                + lambda_hn * loss_hn
            )

        # One scaled backward on the summed loss; every loss term must be part
        # of total_loss so the AMP scaler covers it.
        loss_scaler._scaler.scale(total_loss).backward()

        split_sizes = [d["bs"] for d in cached_data]
        v_grads = local_v_concat.grad.split(split_sizes, dim=0)
        t_grads = local_t_concat.grad.split(split_sizes, dim=0)

        del local_v_concat, local_t_concat
        torch.cuda.empty_cache()

        if not math.isfinite(total_loss.item()):
            print(f"Loss is {total_loss.item()}, stopping")
            sys.exit(1)

        metric_logger.update(
            loss_nce=float(loss_nce.item()),
            loss_div=float(loss_div.item()),
            loss_hn=float(loss_hn.item()),
            total=float(total_loss.item()),
        )
        if (misc.is_main_process() and args.use_wandb
                and WANDB_AVAILABLE and wandb.run is not None):
            log_dict = {
                "train/loss_nce": float(loss_nce.item()),
                "train/loss_div": float(loss_div.item()),
                "train/loss_hn": float(loss_hn.item()),
                "train/total_loss": float(total_loss.item()),
                "train/global_bs": total_bs,
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            for i, s in enumerate(ACTIVE_SLOTS):
                log_dict[f"train/beta_{s}"] = float(beta[i].item())
            if hn_stats is not None:
                log_dict["train/hn_gap_mean"] = hn_stats["gap_mean"]
                log_dict["train/hn_active_frac"] = hn_stats["active_frac"]
                for m, v in enumerate(hn_stats["argmax_hist"]):
                    log_dict[f"train/hn_argmax_m{m}"] = float(v)
            if nce_scale_logits is not None:
                log_dict["train/nce_scale"] = float(
                    nce_scale_logits.detach().exp().item()
                )
                log_dict["train/nce_scale_logits"] = float(
                    nce_scale_logits.detach().item()
                )
            wandb.log(log_dict, step=step)

        # Phase 3: re-forward each micro-batch and backprop the cached gradients.
        for i, c in enumerate(cached_data):
            torch.cuda.empty_cache()
            sync_ctx = (
                model.no_sync() if hasattr(model, "no_sync")
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    c_video = [v.to(device, non_blocking=True)
                               for v in c["video"]]
                    c_v_inp = c["v_inputs"].to(device, non_blocking=True)
                    c_v_msk = c["v_masks"].to(device, non_blocking=True)
                    c_t_inp = c["t_inputs"].to(device, non_blocking=True)
                    c_t_msk = c["t_masks"].to(device, non_blocking=True)

                    c_v_slots, _ = extract_video_slot_embs(
                        c_video, c_v_inp, c_v_msk
                    )
                    c_v_concat = _concat_slots(c_v_slots)

                    c_t_slots = extract_text_slot_embs(c_t_inp, c_t_msk)
                    c_t_concat = _concat_slots(c_t_slots)

                    surrogate = (
                        torch.sum(c_v_concat * v_grads[i])
                        + torch.sum(c_t_concat * t_grads[i])
                    )
                surrogate.backward()

        if dist.is_initialized() and dist.get_world_size() > 1:
            ws = float(dist.get_world_size())
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
                    p.grad.data.div_(ws)

        loss_scaler._scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        prev_scale = loss_scaler._scaler.get_scale()
        loss_scaler._scaler.step(optimizer)
        loss_scaler._scaler.update()
        new_scale = loss_scaler._scaler.get_scale()
        if not torch.isfinite(grad_norm) and misc.is_main_process():
            print(f"  [AMP] non-finite grad_norm at step {step}, "
                  f"optimizer step skipped "
                  f"(scale {prev_scale:.0f} → {new_scale:.0f})")

        cached_v_concat.clear()
        cached_t_concat.clear()
        cached_data.clear()
        cached_vid_ids.clear()
        optimizer.zero_grad()

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    stats = {k: m.global_avg for k, m in metric_logger.meters.items()}
    return stats, global_step + len(data_loader)
