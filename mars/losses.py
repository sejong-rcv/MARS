from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F


def slot_score(v_stack, t_stack, beta_logits=None, nce_scale_logits=None):
    M = v_stack.size(1)
    S_per_token = torch.einsum("bmd,cmd->mbc", v_stack, t_stack)  # [M, B, B]

    if beta_logits is None:
        beta = v_stack.new_full((M,), 1.0 / M)
    else:
        beta = F.softmax(beta_logits, dim=0)

    S = (beta.view(M, 1, 1) * S_per_token).sum(dim=0)             # [B, B]
    if nce_scale_logits is not None:
        S = S * nce_scale_logits.exp().to(S.dtype)
    return S, S_per_token, beta


def _hash_vid_int64(s: str) -> int:
    h = hashlib.md5(str(s).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=True)


def _vids_to_tensor(vids, device):
    return torch.tensor(
        [_hash_vid_int64(v) for v in vids],
        dtype=torch.long, device=device,
    )


def multi_positive_infonce(S, pos_mask, temperature):
    log_p_v2t = F.log_softmax(S / temperature, dim=1)
    log_p_t2v = F.log_softmax(S.t() / temperature, dim=1)

    pos_v2t = pos_mask
    pos_t2v = pos_mask.t()

    cnt_v2t = pos_v2t.sum(dim=1).clamp(min=1).to(S.dtype)
    cnt_t2v = pos_t2v.sum(dim=1).clamp(min=1).to(S.dtype)

    loss_v2t = -((log_p_v2t * pos_v2t.to(S.dtype)).sum(dim=1) / cnt_v2t).mean()
    loss_t2v = -((log_p_t2v * pos_t2v.to(S.dtype)).sum(dim=1) / cnt_t2v).mean()
    return 0.5 * (loss_v2t + loss_t2v)


def hardneg_slot_loss(
    S,
    S_per_token,
    pos_mask=None,
    margin: float = 0.05,
    topk: int = 1,
):
    M, B, _ = S_per_token.shape
    device = S.device

    if pos_mask is None:
        pos_mask = torch.eye(B, device=device, dtype=torch.bool)

    neg_mask = ~pos_mask
    min_neg_row = int(neg_mask.sum(dim=1).min().item()) if B > 0 else 0
    min_neg_col = int(neg_mask.sum(dim=0).min().item()) if B > 0 else 0
    K = min(int(topk), min_neg_row, min_neg_col)
    if K <= 0:
        zero = S.new_zeros(())
        stats = {"gap_mean": 0.0, "active_frac": 0.0}
        stats["argmax_hist"] = [0.0 for _ in range(M)]
        return zero, stats

    # Mine Top-K hard negatives from the detached aggregated S.
    S_hn = S.detach().masked_fill(pos_mask, float("-inf"))
    j_neg = S_hn.topk(k=K, dim=1).indices
    i_neg = S_hn.topk(k=K, dim=0).indices.transpose(0, 1).contiguous()

    # Per-slot pos − neg gaps over the Top-K negatives.
    idx = torch.arange(B, device=device)
    pos       = S_per_token[:, idx, idx]                         # [M, B]
    neg_v2t   = S_per_token[:, idx[:, None], j_neg]              # [M, B, K]
    delta_v2t = pos.unsqueeze(-1) - neg_v2t                      # [M, B, K]
    neg_t2v   = S_per_token[:, i_neg, idx[:, None]]              # [M, B, K]
    delta_t2v = pos.unsqueeze(-1) - neg_t2v                      # [M, B, K]

    def _direction_loss(delta):
        # delta: [M, B, K]
        gap = delta.max(dim=0).values                            # [B, K]
        with torch.no_grad():
            arg = delta.argmax(dim=0).reshape(-1)                # [B*K]
            hist = torch.zeros(M, device=device, dtype=delta.dtype)
            hist.scatter_add_(0, arg, torch.ones_like(arg, dtype=delta.dtype))
            hist /= max(B * K, 1)
        extra = {"argmax_hist": hist}
        loss = torch.relu(margin - gap).mean()
        with torch.no_grad():
            gap_mean = gap.mean().detach()
            active_frac = (gap < margin).to(gap.dtype).mean().detach()
        return loss, gap_mean, active_frac, extra

    loss_v2t, gap_mean_v2t, act_v2t, ex_v2t = _direction_loss(delta_v2t)
    loss_t2v, gap_mean_t2v, act_t2v, ex_t2v = _direction_loss(delta_t2v)

    loss = 0.5 * (loss_v2t + loss_t2v)

    stats = {
        "gap_mean":    float(0.5 * (gap_mean_v2t + gap_mean_t2v).item()),
        "active_frac": float(0.5 * (act_v2t + act_t2v).item()),
    }
    stats["argmax_hist"] = (
        0.5 * (ex_v2t["argmax_hist"] + ex_t2v["argmax_hist"])
    ).tolist()

    return loss, stats


def diversity_loss_cosine(v_stack, t_stack):
    M = v_stack.size(1)
    if M <= 1:
        return v_stack.new_zeros(())

    # [B, M, M]
    gram_v = torch.bmm(v_stack, v_stack.transpose(1, 2))
    gram_t = torch.bmm(t_stack, t_stack.transpose(1, 2))

    eye = torch.eye(M, device=v_stack.device, dtype=v_stack.dtype)
    off_v = ((gram_v ** 2) * (1 - eye)).sum(dim=(1, 2))           # [B]
    off_t = ((gram_t ** 2) * (1 - eye)).sum(dim=(1, 2))           # [B]
    denom = float(M * (M - 1))
    return 0.5 * (off_v.mean() + off_t.mean()) / denom


def diversity_loss_alpha_ortho(ws_modules):
    if not ws_modules:
        return torch.zeros(())
    rows = []
    for ws in ws_modules:
        if ws.use_softmax:
            a = F.softmax(ws.w / ws.temperature, dim=0)
        else:
            a = ws.w
        rows.append(a)
    A = torch.stack(rows, dim=0)                                  # [M, K]
    M = A.size(0)
    eye = torch.eye(M, device=A.device, dtype=A.dtype)
    return ((A @ A.t()) - eye).pow(2).sum()
