# isort: skip_file — CUBLAS_WORKSPACE_CONFIG must be set before torch is
# imported, so the import block cannot be reordered.

from __future__ import annotations

import argparse
import json
import os
# Must be set before CUDA/cuBLAS contexts are created for deterministic matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import random
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import timm.optim.optim_factory as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from mars.model import (
    ACTIVE_SLOTS,
    _legacy_key_remap,
    build_model,
    configure_slots,
)
from mars.dataloader import load_data_slots as load_data
from mars.retrieval_utils import _get_recall, evaluate_and_save, evaluation
from mars.training_utils import train_one_epoch

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def get_args_parser():
    p = argparse.ArgumentParser("MARS", add_help=False)

    p.add_argument("--dataset", default="DiDeMo")
    p.add_argument(
        "--data_root", default="./data",
        help="Root holding <data_root>/<dataset>/{features,*.json}.")
    p.add_argument(
        "--multi_positive", action="store_true",
        help="Treat every caption of the same video as a positive "
             "(multi-positive InfoNCE) and exclude same-video pairs from the "
             "hard-negative pool. Required for MSRVTT, whose train split has "
             "20 captions per video; leave off for one-caption-per-video "
             "datasets.")
    p.add_argument(
        "--model_path",
        default="./pretrained/VideoChat-Flash-Qwen2-7B_res448",
    )

    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--batch_size_eval", type=int, default=8)
    p.add_argument("--accum_iter", type=int, default=20)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min_lr", type=float, default=0.0)
    p.add_argument("--warmup_epochs", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--pin_mem", action="store_true", default=True)

    p.add_argument("--lora_r", type=int, default=128)
    p.add_argument("--lora_alpha", type=int, default=256)
    p.add_argument("--lora_drop", type=float, default=0.05)
    p.add_argument("--gradient_checkpointing",
                   action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--nce_scale_init", type=float, default=10.0)
    p.add_argument("--nce_scale_freeze", action=argparse.BooleanOptionalAction,
                   default=True)

    # MARS parameters
    p.add_argument("--M", type=int, default=4,
                   help="Number of retrieval slots.")
    p.add_argument("--lambda_div", type=float, default=0.1,
                   help="Diversity regularizer weight.")
    p.add_argument("--beta_learnable", action="store_true",
                   help="If set, β = softmax(b_logits) is learnable. "
                        "Default off → uniform β = 1/M.")
    p.add_argument("--div_kind", type=str, default="cosine",
                   choices=["cosine", "alpha_ortho"],
                   help="Diversity loss kind. cosine = pairwise cos² on "
                        "L2-normed token embeddings. alpha_ortho = "
                        "Frobenius orthogonality on per-token α layer "
                        "weights.")

    # Hard-negative loss parameters
    p.add_argument("--lambda_hn", type=float, default=0.05,
                   help="Weight for hard-negative slot specialization "
                        "loss. 0 disables.")
    p.add_argument("--hn_margin", type=float, default=0.04,
                   help="Margin δ in cosine units.")
    p.add_argument("--hn_topk", type=int, default=1,
                   help="Number of hardest negatives per query.")

    p.add_argument(
        "--multi_layer_indices", type=int, nargs="+",
        default=[
            -28, -27, -26, -25, -24, -23, -22, -21,
            -20, -19, -18, -17, -16, -15, -14, -13,
            -12, -11, -10, -9, -8, -7, -6, -5,
            -4, -3, -2, -1,
        ],
    )

    # Weighted-sum fusion parameters
    p.add_argument("--use_weighted_sum", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Replace mean(dim=K) with M learnable softmax-"
                        "weighted sums (one per slot token). Off → all "
                        "tokens use mean fallback.")
    p.add_argument("--ws_no_softmax", action="store_true")
    p.add_argument("--ws_use_gain", action="store_true")
    p.add_argument("--ws_lr_mult", type=float, default=100.0,
                   help="LR multiplier for WS params relative to args.lr.")
    p.add_argument("--ws_temperature", type=float, default=1.0)

    p.add_argument("--use_summarize_prompt", action="store_true",
                   help="If set, use LamRA-style "
                        "'Summarize above {video|sentence} in one word: ' "
                        "prompts instead of the default "
                        "'Represent this {video|text} in detail.' prompts.")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", default="./checkpoint/mars")
    p.add_argument("--log_dir", default=None)
    p.add_argument("--start_epoch", type=int, default=0)
    p.add_argument("--no_save_weights", action="store_true")
    p.add_argument("--eval", action="store_true",
                   help="Run evaluation only (requires --resume).")
    p.add_argument("--resume", default="",
                   help="Checkpoint path to load before eval/train.")
    p.add_argument(
        "--save_embs_path", default=None,
        help="If set (used with --eval), dump per-slot embeddings to this "
             "path as a .pt file. Format: {v_stack [N,M,D], t_stack [N,M,D], "
             "beta [M], slots [list[str]], vids [list[str]], M, dataset, "
             "resume}."
    )
    p.add_argument(
        "--save_scores_path", default=None,
        help="If set (used with --eval), dump β-fused sim matrices as "
             "{'v2t': [N_v, N_t], 't2v': [N_t, N_v]} to this path."
    )

    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", default="MARS")
    p.add_argument("--wandb_run_name", default=None)

    p.add_argument("--world_size", type=int, default=1)
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--dist_on_itp", action="store_true")
    p.add_argument("--dist_url", default="env://")
    p.add_argument("--device", default="cuda")

    return p


def main(args):
    misc.init_distributed_mode(args)
    device = torch.device(args.device)

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    # Deterministic kernels so results reproduce exactly.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    configure_slots(args.M)

    if (misc.is_main_process() and args.use_wandb and WANDB_AVAILABLE):
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or Path(args.output_dir).name,
            config=vars(args),
        )

    (model, tokenizer, slot_ids, ws_modules, beta_logits, nce_scale_logits,
     slot_emb_p) = build_model(args, device)

    if misc.is_main_process() and args.lambda_hn > 0.0 and args.M > 1:
        print(
            f"[hn-slot] λ_hn={args.lambda_hn}  δ={args.hn_margin}  "
            f"topk={args.hn_topk}"
        )
    elif misc.is_main_process() and args.lambda_hn > 0.0 and args.M == 1:
        print(
            "[hn-slot] M=1 → hard-negative slot specialization disabled "
            "(loss requires multiple slots)"
        )

    if args.multi_positive and misc.is_main_process():
        print("[multi-positive] every caption of the same video counts as a "
              "positive; same-video pairs are excluded from the "
              "hard-negative pool")
    elif (not args.multi_positive and args.dataset == "MSRVTT"
          and not args.eval and misc.is_main_process()):
        print("[multi-positive] WARNING: MSRVTT train has 20 captions per "
              "video, so without --multi_positive the other 19 are treated "
              "as negatives. Pass --multi_positive (see scripts/msrvtt.sh).")

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu],
            find_unused_parameters=True,
        )
        model_without_ddp = model.module

    # Dataloaders
    data_loader_val = load_data(
        args, tokenizer=tokenizer, image_processor=None, split="test",
    )
    data_loader_train = None
    if not args.eval:
        data_loader_train = load_data(
            args, tokenizer=tokenizer, image_processor=None, split="train",
        )

    if args.resume:
        misc.load_model(args, model_without_ddp, None, None,
                        key_remap=_legacy_key_remap)

    # Evaluation only
    if args.eval:
        evaluate_and_save(
            model, data_loader_val, device, tokenizer, slot_ids, args,
            beta_logits=beta_logits if args.beta_learnable else None,
        )
        return

    # Optimizer
    param_groups = optim_factory.param_groups_weight_decay(
        model_without_ddp, args.weight_decay
    )

    if args.use_weighted_sum and args.ws_lr_mult != 1.0:
        ws_param_ids = {
            id(p) for n, p in model_without_ddp.named_parameters()
            if "weighted_sum" in n and p.requires_grad
        }
        ws_params = []
        for g in param_groups:
            kept = []
            for p in g["params"]:
                if id(p) in ws_param_ids:
                    ws_params.append(p)
                else:
                    kept.append(p)
            g["params"] = kept
        if ws_params:
            param_groups.append({
                "params": ws_params,
                "weight_decay": 0.0,
                "lr_scale": args.ws_lr_mult,
            })
            if misc.is_main_process():
                print(f"[WS] separate optimizer group: "
                      f"{sum(p.numel() for p in ws_params)} params  "
                      f"lr_scale={args.ws_lr_mult} "
                      f"(peak lr ≈ {args.lr * args.ws_lr_mult:.2e})")

    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, betas=(0.9, 0.95)
    )

    slot_emb_in_opt = any(
        id(p) == id(slot_emb_p)
        for g in optimizer.param_groups
        for p in g["params"]
    )
    assert slot_emb_in_opt, (
        "[slot gate] slot_token_emb is not in optimizer.param_groups — "
        "the parameter has requires_grad=True but no optimizer step "
        "will move it. Refusing to launch training."
    )
    if misc.is_main_process():
        print(f"[slot gate] slot_token_emb in optimizer ✓")

    loss_scaler = NativeScaler()

    # Training
    best_r_mean = -1.0
    global_step = 0
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed and hasattr(data_loader_train, "sampler"):
            try:
                data_loader_train.sampler.set_epoch(epoch)
            except AttributeError:
                pass

        train_stats, global_step = train_one_epoch(
            model, data_loader_train, optimizer, device, epoch,
            loss_scaler, slot_ids, args, global_step=global_step,
            ws_modules=ws_modules,
            beta_logits=beta_logits,
            nce_scale_logits=nce_scale_logits,
        )

        (ms_t2v, ms_v2t, per_slot_t2v, per_slot_v2t,
         off_v_mean, off_t_mean, beta_used) = evaluation(
            model, data_loader_val, device, tokenizer, slot_ids, args,
            beta_logits=beta_logits if args.beta_learnable else None,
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
                f"[epoch {epoch}] combined: "
                f"T2V R@1={rec_ms['t2v_r1']:.2f}  "
                f"V2T R@1={rec_ms['v2t_r1']:.2f}  "
                f"R_mean={rec_ms['r_mean']:.2f}  | "
                f"per-token T2V R@1={per_slot_t2v_r1}  "
                f"off-diag |cos| v={off_v_mean:.4f}  t={off_t_mean:.4f}"
            )
            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps({
                    "epoch": epoch,
                    "combined": rec_ms,
                    "per_slot": per_slot_rec,
                    "off_diag_cos_v": off_v_mean,
                    "off_diag_cos_t": off_t_mean,
                    "beta": beta_used,
                    **{f"train_{k}": v for k, v in train_stats.items()},
                }) + "\n")

            if args.use_wandb and WANDB_AVAILABLE and wandb.run is not None:
                log_dict = {
                    "eval/t2v_r1": rec_ms["t2v_r1"],
                    "eval/t2v_r5": rec_ms["t2v_r5"],
                    "eval/v2t_r1": rec_ms["v2t_r1"],
                    "eval/r_mean": rec_ms["r_mean"],
                    "eval/off_diag_cos_v": off_v_mean,
                    "eval/off_diag_cos_t": off_t_mean,
                    "epoch": epoch,
                }
                for s in ACTIVE_SLOTS:
                    log_dict[f"eval/per_slot_t2v_r1_{s}"] = (
                        per_slot_rec[s]["t2v_r1"]
                    )
                wandb.log(log_dict, step=global_step)

            if rec_ms["r_mean"] > best_r_mean:
                best_r_mean = rec_ms["r_mean"]
                if not args.no_save_weights:
                    misc.save_model(
                        args=args, model=model,
                        model_without_ddp=model_without_ddp,
                        optimizer=optimizer,
                        loss_scaler=loss_scaler, epoch=epoch,
                        name="checkpoint_best"
                    )

    if misc.is_main_process():
        print(f"[done] best R_mean = {best_r_mean:.2f}")


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
