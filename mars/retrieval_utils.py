from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import util.misc as misc

from mars.model import ACTIVE_SLOTS, get_slot_embs, get_slot_offsets


def _get_recall(t2v, v2t, t2v_ids, v2t_ids):
    def _ranks(matrix, id_map):
        ranks = np.zeros(matrix.shape[0])
        for idx, score in enumerate(matrix):
            inds = np.argsort(score)[::-1]
            gt = id_map[idx]
            if isinstance(gt, int):
                ranks[idx] = np.where(inds == gt)[0][0]
            else:
                ranks[idx] = min(np.where(inds == g)[0][0] for g in gt)
        return ranks

    r = _ranks(v2t, v2t_ids)
    v2t_r1 = 100.0 * (r < 1).mean()
    v2t_r5 = 100.0 * (r < 5).mean()
    v2t_r10 = 100.0 * (r < 10).mean()
    r = _ranks(t2v, t2v_ids)
    t2v_r1 = 100.0 * (r < 1).mean()
    t2v_r5 = 100.0 * (r < 5).mean()
    t2v_r10 = 100.0 * (r < 10).mean()
    v2t_mean = (v2t_r1 + v2t_r5 + v2t_r10) / 3
    t2v_mean = (t2v_r1 + t2v_r5 + t2v_r10) / 3
    return {
        "t2v_r1": round(t2v_r1, 2),
        "t2v_r5": round(t2v_r5, 2),
        "t2v_r10": round(t2v_r10, 2),
        "v2t_r1": round(v2t_r1, 2),
        "v2t_r5": round(v2t_r5, 2),
        "v2t_r10": round(v2t_r10, 2),
        "r_mean": round((v2t_mean + t2v_mean) / 2, 2),
    }


@torch.no_grad()
def evaluation(model, data_loader, device, tokenizer, slot_ids, args,
               beta_logits=None):
    model.eval()
    unwrapped = model.module if hasattr(model, "module") else model
    metric_logger = misc.MetricLogger(delimiter="  ")
    print_freq = max(1, len(data_loader) // 4)

    buf_v = {s: [] for s in ACTIVE_SLOTS}
    buf_t = {s: [] for s in ACTIVE_SLOTS}

    for _, data in enumerate(
        metric_logger.log_every(data_loader, print_freq, "[eval]")
    ):
        bs = len(data["video"])
        video = [v.to(device) for v in data["video"]]
        v_inp = data["video_prompt_ids"].to(device)
        v_msk = data["video_prompt_masks"].to(device)

        with torch.autocast(device_type="cuda", dtype=torch.float32):
            (
                _, _, v_attn_msk, _, v_embeds, _
            ) = unwrapped.prepare_inputs_labels_for_multimodal(
                v_inp, None, v_msk, None, None, video,
                modalities=["video"] * bs,
                image_sizes=[(448, 448)] * bs,
                video_feature=True, tvg=False, cpn=False,
            )
            v_out = model(
                inputs_embeds=v_embeds, attention_mask=v_attn_msk,
                output_hidden_states=True, return_dict=True,
            )
        v_offsets = get_slot_offsets(v_inp, v_msk, slot_ids, device)
        v_slots = get_slot_embs(
            v_out.hidden_states, v_attn_msk, v_offsets, device
        )
        for s in ACTIVE_SLOTS:
            buf_v[s].append(v_slots[s].cpu())

        t_inp = data["text_prompt_ids"].to(device)
        t_msk = data["text_prompt_masks"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float32):
            t_out = model(
                input_ids=t_inp, attention_mask=t_msk,
                output_hidden_states=True, return_dict=True,
            )
        t_offsets = get_slot_offsets(t_inp, t_msk, slot_ids, device)
        t_slots = get_slot_embs(
            t_out.hidden_states, t_msk, t_offsets, device
        )
        for s in ACTIVE_SLOTS:
            buf_t[s].append(t_slots[s].cpu())

    for s in ACTIVE_SLOTS:
        buf_v[s] = torch.cat(buf_v[s], dim=0).to(device)
        buf_t[s] = torch.cat(buf_t[s], dim=0).to(device)

    # DDP all-gather + de-interleave (DistributedSampler interleaves indices).
    if dist.is_initialized() and dist.get_world_size() > 1:
        ws = dist.get_world_size()
        total = len(data_loader.dataset)
        for s in ACTIVE_SLOTS:
            vb = [torch.zeros_like(buf_v[s]) for _ in range(ws)]
            tb = [torch.zeros_like(buf_t[s]) for _ in range(ws)]
            dist.all_gather(vb, buf_v[s].contiguous())
            dist.all_gather(tb, buf_t[s].contiguous())
            stk_v = torch.stack(vb)
            stk_t = torch.stack(tb)
            buf_v[s] = stk_v.permute(1, 0, 2).reshape(
                -1, stk_v.shape[-1]
            )[:total]
            buf_t[s] = stk_t.permute(1, 0, 2).reshape(
                -1, stk_t.shape[-1]
            )[:total]

    M = len(ACTIVE_SLOTS)
    if beta_logits is None:
        beta = torch.full((M,), 1.0 / M, device=device)
    else:
        beta = F.softmax(beta_logits.detach().to(device), dim=0)

    sims_per_slot = {}
    for s in ACTIVE_SLOTS:
        sims_per_slot[s] = (buf_v[s] @ buf_t[s].T).float()
    ms_v2t = sum(beta[i] * sims_per_slot[s]
                 for i, s in enumerate(ACTIVE_SLOTS)).cpu().numpy()
    ms_t2v = ms_v2t.T

    per_slot_v2t = {s: sims_per_slot[s].cpu().numpy()
                    for s in ACTIVE_SLOTS}
    per_slot_t2v = {s: per_slot_v2t[s].T for s in ACTIVE_SLOTS}

    v_stack_full = torch.stack(
        [buf_v[s] for s in ACTIVE_SLOTS], dim=1
    )                                                              # [N, M, D]
    t_stack_full = torch.stack(
        [buf_t[s] for s in ACTIVE_SLOTS], dim=1
    )

    if (getattr(args, "save_embs_path", None)
            and misc.is_main_process()):
        save_path = Path(args.save_embs_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ds = data_loader.dataset
        total = len(ds)
        vids = [str(ds.data[i]["vid"]) for i in range(total)]
        assert v_stack_full.shape[0] == total, (
            f"v_stack_full rows ({v_stack_full.shape[0]}) != dataset size "
            f"({total}); vids list would be misaligned"
        )
        torch.save(
            {
                "v_stack": v_stack_full.detach().cpu().float(),
                "t_stack": t_stack_full.detach().cpu().float(),
                "beta":    beta.detach().cpu().float(),
                "slots":   list(ACTIVE_SLOTS),
                "vids":    vids,
                "M":       int(M),
                "dataset": args.dataset,
                "resume":  args.resume,
            },
            save_path,
        )
        print(f"[save_embs] wrote {save_path}  "
              f"v_stack={tuple(v_stack_full.shape)} "
              f"t_stack={tuple(t_stack_full.shape)} "
              f"vids={len(vids)} unique={len(set(vids))}")

    gram_v = torch.bmm(v_stack_full, v_stack_full.transpose(1, 2))
    gram_t = torch.bmm(t_stack_full, t_stack_full.transpose(1, 2))
    eye = torch.eye(M, device=v_stack_full.device).unsqueeze(0)
    off_v_mean = ((gram_v.abs()) * (1 - eye)).sum(dim=(1, 2)).mean().item()
    off_t_mean = ((gram_t.abs()) * (1 - eye)).sum(dim=(1, 2)).mean().item()
    if M > 1:
        off_v_mean /= (M * (M - 1))
        off_t_mean /= (M * (M - 1))

    return (ms_t2v, ms_v2t, per_slot_t2v, per_slot_v2t,
            off_v_mean, off_t_mean, beta.detach().cpu().tolist())


def evaluate_and_save(model, data_loader, device, tokenizer, slot_ids, args,
                      beta_logits=None):
    (ms_t2v, ms_v2t, per_slot_t2v, per_slot_v2t,
     off_v_mean, off_t_mean, beta_used) = evaluation(
        model, data_loader, device, tokenizer, slot_ids, args,
        beta_logits=beta_logits,
    )
    if misc.is_main_process():
        n = ms_v2t.shape[0]
        id_map = {i: i for i in range(n)}
        rec_ms = _get_recall(ms_t2v, ms_v2t, id_map, id_map)
        per_slot_rec = {}
        for s in ACTIVE_SLOTS:
            per_slot_rec[s] = _get_recall(
                per_slot_t2v[s], per_slot_v2t[s], id_map, id_map
            )
        per_slot_t2v_r1 = {s: float(r["t2v_r1"])
                           for s, r in per_slot_rec.items()}
        print(
            f"[eval] combined: "
            f"T2V R@1={rec_ms['t2v_r1']:.2f}  "
            f"T2V R@5={rec_ms['t2v_r5']:.2f}  "
            f"V2T R@1={rec_ms['v2t_r1']:.2f}  "
            f"R_mean={rec_ms['r_mean']:.2f}  | "
            f"per-token T2V R@1={per_slot_t2v_r1}  "
            f"off-diag |cos| v={off_v_mean:.4f}  t={off_t_mean:.4f}  "
            f"β={beta_used}"
        )

        # Slot ablation
        ablation_log = []

        def _eval_with_beta(label, beta):
            M = len(ACTIVE_SLOTS)
            assert len(beta) == M
            v2t = sum(
                beta[i] * per_slot_v2t[ACTIVE_SLOTS[i]]
                for i in range(M)
            )
            t2v = v2t.T
            rec = _get_recall(t2v, v2t, id_map, id_map)
            line = (f"[ablation] {label:<20s}  β={[float(b) for b in beta]}  "
                    f"T2V R@1={rec['t2v_r1']:.2f}  "
                    f"T2V R@5={rec['t2v_r5']:.2f}  "
                    f"T2V R@10={rec['t2v_r10']:.2f}  "
                    f"R_mean={rec['r_mean']:.2f}")
            print(line)
            ablation_log.append({"label": label, "beta": list(beta),
                                 "recall": rec})
            return rec

        M_ = len(ACTIVE_SLOTS)
        if M_ == 4:
            _eval_with_beta("uniform_M4",
                            [0.25, 0.25, 0.25, 0.25])
            _eval_with_beta("A_drop_slot4",
                            [1/3, 1/3, 1/3, 0.0])
            _eval_with_beta("B_top2",
                            [0.5, 0.5, 0.0, 0.0])
            rmeans = [per_slot_rec[s]["r_mean"] for s in ACTIVE_SLOTS]
            z = sum(rmeans)
            soft = [r / z for r in rmeans]
            _eval_with_beta("C_rmean_soft", soft)
            _eval_with_beta("C_strong",
                            [0.30, 0.30, 0.25, 0.15])

        with open(os.path.join(args.output_dir, "eval.txt"), "a") as f:
            f.write(json.dumps({
                "resume": args.resume,
                "combined": rec_ms,
                "per_slot": per_slot_rec,
                "off_diag_cos_v": off_v_mean,
                "off_diag_cos_t": off_t_mean,
                "beta": beta_used,
                "slot_ablation": ablation_log,
            }) + "\n")

        if getattr(args, "save_scores_path", None):
            sp = Path(args.save_scores_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"v2t": torch.from_numpy(ms_v2t).float(),
                 "t2v": torch.from_numpy(ms_t2v).float()},
                sp,
            )
            print(f"[save_scores] wrote {sp}  "
                  f"v2t={ms_v2t.shape} t2v={ms_t2v.shape}")
