from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import util.misc as misc

from transformers import AutoTokenizer

from videochat_flash.modeling_videochat_flash import VideoChatFlashQwenForCausalLM
from peft import LoraConfig, TaskType, get_peft_model


ACTIVE_SLOTS: list = []
SLOT_TOKEN_MAP: dict = {}
_POS_WINDOW = (-1,)            # hidden at position BEFORE the slot token

_WS_HOLDER: dict = {}


def configure_slots(M: int):
    ACTIVE_SLOTS[:] = [f"slot_{m+1}" for m in range(M)]
    SLOT_TOKEN_MAP.clear()
    SLOT_TOKEN_MAP.update({s: f"<{s}>" for s in ACTIVE_SLOTS})
    _WS_HOLDER.clear()
    _WS_HOLDER.update({s: None for s in ACTIVE_SLOTS})


def _legacy_key_remap(key: str) -> str:
    """Map parameter names saved before the lart_* -> slot_* rename."""
    for old, new in (
        ("lart_patch.lart_token_emb", "slot_patch.slot_token_emb"),
        ("weighted_sum_lart_", "weighted_sum_slot_"),
        ("lart_beta_logits", "slot_beta_logits"),
        ("lart_nce_scale_logits", "slot_nce_scale_logits"),
    ):
        key = key.replace(old, new)
    return key


class WeightedSumFusion(nn.Module):
    def __init__(
        self,
        K: int,
        use_softmax: bool = True,
        use_gain: bool = False,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.K = K
        self.use_softmax = use_softmax
        self.temperature = temperature
        init = torch.zeros(K) if use_softmax else torch.full((K,), 1.0 / K)
        self.w = nn.Parameter(init)
        self.gain = nn.Parameter(torch.ones(())) if use_gain else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_softmax:
            w = F.softmax(self.w / self.temperature, dim=0)
        else:
            w = self.w
        out = torch.einsum("k,bkd->bd", w, x)
        if self.gain is not None:
            out = out * self.gain
        return out


class SlotEmbeddingPatch(nn.Module):
    def __init__(self, M: int, D: int, slot_token_ids: list[int]):
        super().__init__()
        assert len(slot_token_ids) == M, (
            f"slot_token_ids length {len(slot_token_ids)} != M={M}"
        )
        self.M = M
        self.slot_token_emb = nn.Parameter(torch.empty(M, D))
        self.register_buffer(
            "slot_token_ids", torch.tensor(slot_token_ids, dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def init_from_norm_(self, target_norm: float):
        torch.nn.init.normal_(self.slot_token_emb)
        n = self.slot_token_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.slot_token_emb.mul_(target_norm / n)

    def make_hook(self):
        param = self.slot_token_emb
        ids = self.slot_token_ids
        M = self.M

        def hook(module, input_args, output):
            if not input_args:
                return output
            input_ids = input_args[0]
            if input_ids is None or input_ids.dim() < 2:
                return output
            for m in range(M):
                lid = ids[m]
                mask = (input_ids == lid).unsqueeze(-1)
                output = torch.where(
                    mask,
                    param[m].view(1, 1, -1).to(output.dtype),
                    output,
                )
            return output

        return hook


def add_slot_tokens(tokenizer, model):
    tokens = [SLOT_TOKEN_MAP[s] for s in ACTIVE_SLOTS]
    existing = set(tokenizer.get_vocab().keys())
    new_tokens = [t for t in tokens if t not in existing]
    if new_tokens:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": new_tokens}
        )
        print(f"[mars] added {len(new_tokens)} tokens: {new_tokens}")
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.resize_token_embeddings(len(tokenizer))
    slot_ids = {
        s: tokenizer.convert_tokens_to_ids(SLOT_TOKEN_MAP[s])
        for s in ACTIVE_SLOTS
    }
    print(f"[mars] slot_ids = {slot_ids}")
    return slot_ids


def get_slot_offsets(orig_ids, orig_masks, slot_ids, device):
    B, L = orig_ids.shape
    idx_range = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
    last_orig = (orig_masks.int() * idx_range).argmax(dim=1)
    offsets = {}
    for s, sid in slot_ids.items():
        match = (orig_ids == sid).int()
        token_pos = match.argmax(dim=1)
        found = match.any(dim=1)
        off = last_orig - token_pos
        off[~found] = 0
        offsets[s] = off
    return offsets


def get_slot_embs(hidden_tuple, expanded_masks, offsets, device):
    if not isinstance(hidden_tuple, (list, tuple)):
        hidden_tuple = [hidden_tuple]
    B, L, D = hidden_tuple[0].shape

    idx_range = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
    last_new = (expanded_masks.int() * idx_range).argmax(dim=1)

    slot_embs = {}
    b_idx = torch.arange(B, device=device)
    for s, off in offsets.items():
        slot_pos = (last_new - off).clamp(0, L - 1)
        pos = (slot_pos + _POS_WINDOW[0]).clamp(0, L - 1)
        per_layer = torch.stack(
            [h[b_idx, pos, :] for h in hidden_tuple], dim=0
        )                                                       # [K, B, D]

        ws = _WS_HOLDER.get(s)
        if ws is None:
            emb = per_layer.mean(dim=0).float()
        else:
            stack = per_layer.permute(1, 0, 2).contiguous()     # [B, K, D]
            emb = ws(stack).float()
        slot_embs[s] = F.normalize(emb, dim=-1)
    return slot_embs


def _concat_slots(slot_embs):
    return torch.cat([slot_embs[s] for s in ACTIVE_SLOTS], dim=-1)


def _split_slots(concat):
    D = concat.size(-1) // len(ACTIVE_SLOTS)
    return {s: concat[:, i * D:(i + 1) * D] for i, s in enumerate(ACTIVE_SLOTS)}


def _stack_slots(slot_dict):
    return torch.stack([slot_dict[s] for s in ACTIVE_SLOTS], dim=1)


def build_model(args, device):
    # Model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = VideoChatFlashQwenForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True
    ).half().to(device)

    slot_ids = add_slot_tokens(tokenizer, model)

    # Trainable slot embeddings, spliced in by a hook on embed_tokens
    emb_module = model.get_input_embeddings()
    emb_dim = emb_module.weight.shape[1]
    target_norm = (
        emb_module.weight[:-args.M].float().norm(dim=-1).mean().item()
    )
    slot_token_ids_list = [slot_ids[s] for s in ACTIVE_SLOTS]
    slot_patch = SlotEmbeddingPatch(args.M, emb_dim, slot_token_ids_list).to(device)
    slot_patch.init_from_norm_(target_norm)
    model.slot_patch = slot_patch
    emb_module.register_forward_hook(slot_patch.make_hook())
    print(f"[mars] SlotEmbeddingPatch attached  M={args.M}  D={emb_dim}  "
          f"target_norm={target_norm:.4f}  "
          f"slot_token_ids={slot_token_ids_list}")

    # LoRA on mm_projector.mlp
    mlp_peft = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["0", "2"], lora_dropout=args.lora_drop, bias="none",
    )
    model.model.mm_projector.mlp = get_peft_model(
        model.model.mm_projector.mlp, mlp_peft
    )

    # LoRA on LLM backbone
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, inference_mode=False,
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_drop,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "down_proj", "up_proj",
        ],
    )
    model = get_peft_model(model, peft_cfg)

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        inner = (model.base_model.model if hasattr(model, "base_model")
                 else model)
        if hasattr(inner, "gradient_checkpointing_enable"):
            inner.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        try:
            model.config.use_cache = False
        except AttributeError:
            pass

    qwen2_inner = model.base_model.model.model
    qwen2_inner.output_hidden_layer_idx = tuple(args.multi_layer_indices)
    print(f"[mars] output_hidden_layer_idx={args.multi_layer_indices} "
          f"on {type(qwen2_inner).__name__}")

    # Per-slot weighted-sum fusion (attach before DDP)
    ws_modules = []
    if args.use_weighted_sum:
        K = len(args.multi_layer_indices)
        for s in ACTIVE_SLOTS:
            ws = WeightedSumFusion(
                K=K,
                use_softmax=(not args.ws_no_softmax),
                use_gain=args.ws_use_gain,
                temperature=args.ws_temperature,
            ).to(device)
            setattr(model, f"weighted_sum_{s}", ws)
            _WS_HOLDER[s] = ws
            ws_modules.append(ws)
        if misc.is_main_process():
            n_ws = sum(sum(p.numel() for p in m.parameters())
                       for m in ws_modules)
            print(f"[WS] attached {len(ws_modules)} WeightedSumFusion modules "
                  f"({', '.join(f'weighted_sum_{s}' for s in ACTIVE_SLOTS)})  "
                  f"K={K}  softmax={not args.ws_no_softmax}  "
                  f"temperature={args.ws_temperature}  "
                  f"use_gain={args.ws_use_gain}  "
                  f"total params={n_ws}")
    else:
        for s in ACTIVE_SLOTS:
            _WS_HOLDER[s] = None
        if misc.is_main_process():
            print("[WS] disabled — fallback to mean(dim=K) for all M tokens")

    beta_logits = None
    if args.beta_learnable:
        beta_logits = nn.Parameter(torch.zeros(args.M, device=device))
        model.slot_beta_logits = beta_logits
        if misc.is_main_process():
            print(f"[mars] beta_learnable=True  initialized "
                  f"β = uniform 1/M (logits=0)")

    nce_scale_init_log = math.log(args.nce_scale_init)
    if args.nce_scale_freeze:
        nce_scale_logits = None
        args.temperature = args.temperature / args.nce_scale_init
    else:
        nce_scale_logits = nn.Parameter(torch.tensor(
            nce_scale_init_log, device=device, dtype=torch.float32
        ))
        model.slot_nce_scale_logits = nce_scale_logits

    # Freeze everything except LoRA, weighted-sum and slot parameters
    for n, p in model.named_parameters():
        trainable = (
            ("lora_" in n)
            or ("weighted_sum" in n)
            or ("slot_token_emb" in n)
            or ("slot_beta_logits" in n)
            or ("slot_nce_scale_logits" in n)
        )
        p.requires_grad = trainable
        if trainable:
            p.data = p.data.float()

    if misc.is_main_process():
        n_train = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        n_all = sum(p.numel() for p in model.parameters())
        print(f"[param] trainable={n_train:,} / all={n_all:,} "
              f"({100.0 * n_train / n_all:.2f}%)")

    slot_emb_params = [
        (n, p) for n, p in model.named_parameters()
        if "slot_token_emb" in n
    ]
    assert len(slot_emb_params) == 1, (
        f"[slot gate] expected exactly one slot_token_emb param, "
        f"found {len(slot_emb_params)}: {[n for n, _ in slot_emb_params]}"
    )
    _, slot_emb_p = slot_emb_params[0]
    assert slot_emb_p.requires_grad, (
        "[slot gate] slot_token_emb.requires_grad is False — the M "
        "slot token embeddings would not be trainable. This degenerates "
        "MARS to fixed-id + LoRA readout. Refusing to launch training."
    )
    assert slot_emb_p.shape == (args.M, emb_dim), (
        f"[slot gate] slot_token_emb shape mismatch: "
        f"got {tuple(slot_emb_p.shape)}, expected ({args.M}, {emb_dim})"
    )
    if misc.is_main_process():
        print(f"[slot gate] slot_token_emb trainable ✓  "
              f"shape={tuple(slot_emb_p.shape)}  "
              f"requires_grad=True")

    return (model, tokenizer, slot_ids, ws_modules, beta_logits,
            nce_scale_logits, slot_emb_p)
