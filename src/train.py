"""Train the bidirectional flow and select a validation checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import yaml


def available_memory_gb() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    data = {}
    for line in meminfo.read_text().splitlines():
        key, val = line.split(":", 1)
        data[key] = float(val.strip().split()[0]) / (1024.0**2)
    return data.get("MemAvailable")


def cuda_memory_gb(device) -> dict[str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "cuda_allocated_gb": float(torch.cuda.memory_allocated(device) / (1024.0**3)),
            "cuda_reserved_gb": float(torch.cuda.memory_reserved(device) / (1024.0**3)),
            "cuda_max_reserved_gb": float(torch.cuda.max_memory_reserved(device) / (1024.0**3)),
        }
    except Exception:
        return {}


def load_config(path: Union[str, Path]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_dist():
    import torch
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return True, local_rank, world
    return False, 0, 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np_seed = int(seed) % (2**32 - 1)
    torch_seed = int(seed) % (2**63 - 1)
    np.random.seed(np_seed)
    try:
        import torch

        torch.manual_seed(torch_seed)
        torch.cuda.manual_seed_all(torch_seed)
    except Exception:
        pass


def is_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def apply_train_scope(model, scope: str | None) -> dict[str, Any]:
    normalized = str(scope or "all").strip().lower()
    if normalized in {"", "all", "full"}:
        return {
            "type": "train_scope",
            "scope": "all",
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen_params": 0,
            "trainable_tensors_preview": [],
        }

    def keep_trainable(name: str) -> bool:
        if normalized in {"adapter_only", "condition_adapter"}:
            return name.startswith("condition_encoder.") or ".cond_affine." in name
        if normalized == "condition_encoder":
            return name.startswith("condition_encoder.")
        if normalized in {"flow", "flow_only", "generator", "flow_generator"}:
            return name.startswith("flow.")
        if normalized == "flow_adapter":
            return ".cond_affine." in name
        if normalized in {"flow_and_condition", "condition_flow"}:
            return name.startswith("condition_encoder.") or name.startswith("flow.")
        if normalized in {"forward_predictor", "predictor", "aero_predictor"}:
            return name.startswith("forward_predictor.")
        if normalized in {"forward_and_condition", "predictor_and_condition"}:
            return name.startswith("forward_predictor.") or name.startswith("condition_encoder.")
        raise ValueError(
            "Unsupported train.scope. Expected one of: all, adapter_only, "
            "condition_encoder, flow, flow_adapter, flow_and_condition, "
            "forward_predictor, or forward_and_condition."
        )

    trainable_names: list[str] = []
    frozen_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        trainable = keep_trainable(name)
        param.requires_grad_(trainable)
        if trainable:
            trainable_params += param.numel()
            if len(trainable_names) < 24:
                trainable_names.append(name)
        else:
            frozen_params += param.numel()
    if trainable_params == 0:
        raise ValueError(f"train.scope={scope!r} left no trainable parameters")
    return {
        "type": "train_scope",
        "scope": normalized,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_tensors_preview": trainable_names,
    }


def make_loader(dataset, batch_size: int, shuffle: bool, workers: int, distributed: bool, pin_memory: bool = False, collate_fn=None, prefetch_factor=None):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=shuffle) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=workers > 0,
        collate_fn=collate_fn,
        prefetch_factor=prefetch_factor if workers > 0 else None,
    )
    return loader, sampler


def maybe_subset_dataset(dataset, limit: Any, seed: int, label: str):
    if limit in (None, "", False):
        return dataset
    limit = int(limit)
    if limit <= 0 or limit >= len(dataset):
        return dataset
    from torch.utils.data import Subset

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(dataset), size=limit, replace=False)).astype(np.int64)
    if is_rank0():
        print(json.dumps({"type": "subset", "split": label, "selected": int(limit), "total": int(len(dataset))}))
    return Subset(dataset, indices.tolist())


@np.errstate(divide="ignore", invalid="ignore")
def regression_metrics(pred_norm: np.ndarray, target_norm: np.ndarray, aero_mean: np.ndarray, aero_std: np.ndarray) -> dict:
    pred = pred_norm * aero_std[2:5] + aero_mean[2:5]
    target = target_norm * aero_std[2:5] + aero_mean[2:5]
    log_cd_error = pred[:, 1] - target[:, 1]
    log_cd_ss_res = float(np.sum(log_cd_error**2))
    log_cd_ss_tot = float(np.sum((target[:, 1] - np.mean(target[:, 1])) ** 2) + 1e-12)
    pred_phys = pred.copy()
    target_phys = target.copy()
    pred_phys[:, 1] = np.exp(pred[:, 1])
    target_phys[:, 1] = np.exp(target[:, 1])
    names = ["cl", "cd", "cm"]
    floors = {"cl": 0.05, "cd": 1e-5, "cm": 0.01}
    out = {}
    out["log_cd_mae"] = float(np.mean(np.abs(log_cd_error)))
    out["log_cd_rmse"] = float(np.sqrt(np.mean(log_cd_error**2)))
    out["log_cd_r2"] = 1.0 - log_cd_ss_res / log_cd_ss_tot
    for i, name in enumerate(names):
        err = pred_phys[:, i] - target_phys[:, i]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        denom = np.maximum(np.abs(target_phys[:, i]), floors[name])
        mape = float(np.mean(np.abs(err) / denom))
        rel_mae = float(mae / max(float(np.mean(np.abs(target_phys[:, i]))), floors[name]))
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((target_phys[:, i] - np.mean(target_phys[:, i])) ** 2) + 1e-12)
        out[f"{name}_mae"] = mae
        out[f"{name}_rmse"] = rmse
        out[f"{name}_mape"] = mape
        out[f"{name}_rel_mae"] = rel_mae
        out[f"{name}_r2"] = 1.0 - ss_res / ss_tot
    return out


def evaluate(
    model,
    loader,
    arrays,
    device,
    max_batches: Optional[int] = None,
    inverse_cycle: bool = False,
    inverse_temperature: float = 0.35,
    generation_geometry: bool = False,
) -> dict:
    import torch

    model.eval()
    preds = []
    targets = []
    inverse_preds = []
    inverse_targets = []
    teacher_preds = []
    teacher_targets = []
    losses = []
    flow_matching_losses = []
    generation_geometry_losses = []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            shape = batch["shape"].to(device, non_blocking=True).float()
            aero = batch["aero"].to(device, non_blocking=True).float()
            out = model(shape, aero, cycle=False)
            preds.append(out.pred_aero.detach().cpu().numpy())
            targets.append(aero[:, 2:5].detach().cpu().numpy())
            losses.append(float(out.forward_loss.detach().cpu()))
            flow_matching_losses.append(float(out.flow_nll.detach().cpu()))
            if inverse_cycle:
                gen_shape = model.generate_shape(aero, temperature=float(inverse_temperature))
                gen_pred, _ = model.predict_aero(gen_shape, aero)
                inverse_preds.append(gen_pred.detach().cpu().numpy())
                inverse_targets.append(aero[:, 2:5].detach().cpu().numpy())
                if generation_geometry and hasattr(model, "parsec_geometry_loss"):
                    generation_geometry_losses.append(float(model.parsec_geometry_loss(gen_shape).detach().cpu()))
            elif generation_geometry and hasattr(model, "generate_shape") and hasattr(model, "parsec_geometry_loss"):
                gen_shape = model.generate_shape(aero, temperature=float(inverse_temperature))
                generation_geometry_losses.append(float(model.parsec_geometry_loss(gen_shape).detach().cpu()))
            teachers = getattr(model, "_aero_teacher", None)
            if teachers is not None:
                if not inverse_cycle and not generation_geometry:
                    gen_shape = model.generate_shape(aero, temperature=float(inverse_temperature))
                teacher_input = torch.cat([gen_shape, aero[:, :2]], dim=-1).float()
                teacher_pred = torch.stack([teacher(teacher_input) for teacher in teachers], dim=0).mean(dim=0)
                teacher_preds.append(teacher_pred.detach().cpu().numpy())
                teacher_targets.append(aero[:, 2:5].detach().cpu().numpy())
            if max_batches is not None and bi + 1 >= max_batches:
                break
    pred = np.concatenate(preds, axis=0)
    target = np.concatenate(targets, axis=0)
    metrics = regression_metrics(pred, target, arrays.aero_norm.mean, arrays.aero_norm.std)
    metrics["forward_loss"] = float(np.mean(losses))
    metrics["flow_matching_loss"] = float(np.mean(flow_matching_losses))
    if generation_geometry_losses:
        metrics["generation_geometry_loss"] = float(np.mean(generation_geometry_losses))
    if inverse_cycle and inverse_preds:
        inverse_pred = np.concatenate(inverse_preds, axis=0)
        inverse_target = np.concatenate(inverse_targets, axis=0)
        metrics.update(
            {
                f"inverse_cycle_{key}": value
                for key, value in regression_metrics(inverse_pred, inverse_target, arrays.aero_norm.mean, arrays.aero_norm.std).items()
            }
        )
    if teacher_preds:
        teacher_pred = np.concatenate(teacher_preds, axis=0)
        teacher_target = np.concatenate(teacher_targets, axis=0)
        metrics.update(
            {
                f"teacher_generated_{key}": value
                for key, value in regression_metrics(
                    teacher_pred,
                    teacher_target,
                    arrays.aero_norm.mean,
                    arrays.aero_norm.std,
                ).items()
            }
        )
    return metrics


def weighted_score(metrics: dict[str, Any], prefix: str = "") -> float:
    names = [f"{prefix}cl_rmse", f"{prefix}cd_rmse", f"{prefix}cm_rmse"]
    return float(metrics[names[0]]) + 20.0 * float(metrics[names[1]]) + float(metrics[names[2]])


def mean_r2_score(metrics: dict[str, Any], prefix: str = "") -> float:
    keys = [f"{prefix}cl_r2", f"{prefix}cd_r2", f"{prefix}cm_r2"]
    values = [float(metrics[key]) for key in keys if key in metrics]
    if not values:
        return float("-inf")
    return float(np.mean(values))


def min_r2_score(metrics: dict[str, Any], prefix: str = "") -> float:
    keys = [f"{prefix}cl_r2", f"{prefix}cd_r2", f"{prefix}cm_r2"]
    values = [float(metrics[key]) for key in keys if key in metrics]
    if not values:
        return float("-inf")
    return float(np.min(values))


def cd_guarded_min_r2_score(metrics: dict[str, Any], cd_floor: float, penalty: float, prefix: str = "") -> float:
    min_r2 = min_r2_score(metrics, prefix)
    cd_r2 = float(metrics.get(f"{prefix}cd_r2", float("-inf")))
    return float(min_r2 - penalty * max(0.0, cd_floor - cd_r2))


def guarded_cm_r2_score(
    metrics: dict[str, Any],
    cl_floor: float,
    cd_floor: float,
    cl_penalty: float,
    cd_penalty: float,
    prefix: str = "",
) -> float:
    """Score moment R2 with penalties for lift or drag below their R2 floors."""
    cm_r2 = float(metrics.get(f"{prefix}cm_r2", float("-inf")))
    cl_r2 = float(metrics.get(f"{prefix}cl_r2", float("-inf")))
    cd_r2 = float(metrics.get(f"{prefix}cd_r2", float("-inf")))
    return float(cm_r2 - cl_penalty * max(0.0, cl_floor - cl_r2) - cd_penalty * max(0.0, cd_floor - cd_r2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train bidirectional AFBench conditional flow.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--resume-strict", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    if cfg["model"]["generator_type"] != "joint_flow_diffusion":
        parser.error("This code trains the bidirectional flow model")

    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    from .dataset import make_torch_dataset, prebatched_collate
    from .models import ResidualMLP
    from .training_model import TrainableAirfoilFlow

    distributed, local_rank, world = setup_dist()
    base_seed = int(cfg.get("seed", 20260507))
    seed_everything(base_seed + local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["run"]["out_dir"])
    if is_rank0():
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config, out_dir / "config.yaml")

    vectorized = bool(cfg["train"].get("vectorized_batches", False))
    collate_fn = prebatched_collate if vectorized else None
    include_coords = bool(cfg["train"].get("load_coords", True))
    train_ds, arrays = make_torch_dataset(cfg["data"]["root"], "train", vectorized=vectorized, include_coords=include_coords)
    val_ds, _ = make_torch_dataset(cfg["data"]["root"], "val", vectorized=vectorized, include_coords=include_coords)
    train_ds = maybe_subset_dataset(train_ds, cfg["data"].get("max_train_samples"), base_seed, "train")
    val_ds = maybe_subset_dataset(val_ds, cfg["data"].get("max_val_samples"), base_seed + 1, "val")
    shape_feature_lower = None
    shape_feature_upper = None
    if int(arrays.shape_vectors.shape[1]) == 11:
        lower_q = float(cfg["loss"].get("generated_feature_range_lower_q", 0.005))
        upper_q = float(cfg["loss"].get("generated_feature_range_upper_q", 0.995))
        if 0.0 <= lower_q < upper_q <= 1.0:
            raw_shapes = np.asarray(arrays.shape_vectors, dtype=np.float32)
            norm_shapes = arrays.shape_norm.encode(raw_shapes)
            shape_feature_lower = np.quantile(norm_shapes, lower_q, axis=0).astype(np.float32).tolist()
            shape_feature_upper = np.quantile(norm_shapes, upper_q, axis=0).astype(np.float32).tolist()
    train_loader, train_sampler = make_loader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        workers=int(cfg["train"].get("workers", 4)),
        distributed=distributed,
        pin_memory=bool(cfg["train"].get("pin_memory", False)),
        collate_fn=collate_fn,
        prefetch_factor=cfg["train"].get("prefetch_factor"),
    )
    val_loader, _ = make_loader(
        val_ds,
        batch_size=int(cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"])),
        shuffle=False,
        workers=max(0, int(cfg["train"].get("workers", 4)) // 2),
        distributed=False,
        pin_memory=bool(cfg["train"].get("pin_memory", False)),
        collate_fn=collate_fn,
        prefetch_factor=cfg["train"].get("prefetch_factor"),
    )
    model = TrainableAirfoilFlow(
        shape_dim=int(arrays.shape_vectors.shape[1]),
        aero_dim=int(arrays.aero_vectors.shape[1]),
        hidden=int(cfg["model"]["hidden"]),
        flow_layers=int(cfg["model"]["flow_layers"]),
        predictor_depth=int(cfg["model"].get("predictor_depth", 5)),
        aero_head_mode=str(cfg["model"].get("aero_head_mode", "shared")),
        dropout=float(cfg["model"].get("dropout", 0.05)),
        moe_experts=int(cfg["model"].get("moe_experts", 0)),
        residual_mlp=bool(cfg["model"].get("residual_mlp", False)),
        gated_residual_blocks=bool(cfg["model"].get("gated_residual_blocks", True)),
        coupling_depth=int(cfg["model"].get("coupling_depth", 3)),
        zero_init_flow=bool(cfg["model"].get("zero_init_flow", False)),
        predictor_hidden=cfg["model"].get("predictor_hidden"),
        forward_loss_weight=float(cfg["loss"].get("forward_loss_weight", 1.0)),
        flow_weight=float(cfg["loss"].get("flow_weight", 0.2)),
        cycle_weight=float(cfg["loss"].get("cycle_weight", 0.05)),
        moe_weight=float(cfg["loss"].get("moe_weight", 0.01)),
        aero_loss_weights=cfg["loss"].get("aero_weights"),
        forward_mse_weight=float(cfg["loss"].get("forward_mse_weight", 0.0)),
        condition_dropout=float(cfg["loss"].get("condition_dropout", 0.0)),
        shape_noise_std=float(cfg["loss"].get("shape_noise_std", 0.0)),
        cycle_samples=int(cfg["loss"].get("cycle_samples", 1)),
        cycle_temperature=float(cfg["loss"].get("cycle_temperature", 0.7)),
        cycle_softmin_beta=float(cfg["loss"].get("cycle_softmin_beta", 0.0)),
        cycle_cvar_weight=float(cfg["loss"].get("cycle_cvar_weight", 0.0)),
        cycle_cvar_quantile=float(cfg["loss"].get("cycle_cvar_quantile", 0.9)),
        tail_risk_weight=float(cfg["loss"].get("tail_risk_weight", 0.0)),
        tail_risk_center=float(cfg["loss"].get("tail_risk_center", 1.5)),
        tail_risk_sharpness=float(cfg["loss"].get("tail_risk_sharpness", 0.35)),
        physical_cd_weight=float(cfg["loss"].get("physical_cd_weight", 0.0)),
        aero_logcd_mean=float(arrays.aero_norm.mean[3]),
        aero_logcd_std=float(arrays.aero_norm.std[3]),
        anchor_cycle_weight=float(cfg["loss"].get("anchor_cycle_weight", 0.0)),
        swap_cycle_weight=float(cfg["loss"].get("swap_cycle_weight", 0.0)),
        swap_latent_detach=bool(cfg["loss"].get("swap_latent_detach", True)),
        condition_response_weight=float(cfg["loss"].get("condition_response_weight", 0.0)),
        condition_response_delta_std=float(cfg["loss"].get("condition_response_delta_std", 0.08)),
        condition_response_temperature=float(cfg["loss"].get("condition_response_temperature", 0.35)),
        internal_consistency_weight=float(cfg["loss"].get("internal_consistency_weight", 0.0)),
        internal_consistency_samples=int(cfg["loss"].get("internal_consistency_samples", 1)),
        internal_consistency_temperature=float(cfg["loss"].get("internal_consistency_temperature", 0.35)),
        internal_consistency_anchor_weight=float(cfg["loss"].get("internal_consistency_anchor_weight", 0.0)),
        internal_consistency_r2_weight=float(cfg["loss"].get("internal_consistency_r2_weight", 0.0)),
        internal_consistency_r2_weights=cfg["loss"].get("internal_consistency_r2_weights", None),
        forward_r2_weight=float(cfg["loss"].get("forward_r2_weight", 0.0)),
        forward_r2_weights=cfg["loss"].get("forward_r2_weights", None),
        condition_embed_dim=int(cfg["model"].get("condition_embed_dim", 0)),
        condition_encoder_depth=int(cfg["model"].get("condition_encoder_depth", 2)),
        condition_fourier_features=bool(cfg["model"].get("condition_fourier_features", False)),
        adaptive_coupling=bool(cfg["model"].get("adaptive_coupling", False)),
        adaptive_coupling_strength=float(cfg["model"].get("adaptive_coupling_strength", 0.25)),
        generator_type=str(cfg["model"].get("generator_type", "realnvp")),
        flow_matching_steps_train=int(cfg["model"].get("flow_matching_steps_train", 4)),
        flow_matching_steps_eval=int(cfg["model"].get("flow_matching_steps_eval", 16)),
        flow_matching_time_embed_dim=int(cfg["model"].get("flow_matching_time_embed_dim", 64)),
        flow_matching_depth=int(cfg["model"].get("flow_matching_depth", 4)),
        flow_matching_solver=str(cfg["model"].get("flow_matching_solver", "heun")),
        flow_matching_sigma_min=float(cfg["model"].get("flow_matching_sigma_min", 0.0)),
        joint_forward_residual_weight=float(cfg["model"].get("joint_forward_residual_weight", 0.0)),
        joint_forward_flow_weight=float(cfg["model"].get("joint_forward_flow_weight", 1.0)),
        generated_geometry_weight=float(cfg["loss"].get("generated_geometry_weight", 0.0)),
        generated_distribution_weight=float(cfg["loss"].get("generated_distribution_weight", 0.0)),
        generated_geometry_cvar_weight=float(cfg["loss"].get("generated_geometry_cvar_weight", 0.0)),
        generated_geometry_cvar_quantile=float(cfg["loss"].get("generated_geometry_cvar_quantile", 0.85)),
        generated_geometry_temperature=float(cfg["loss"].get("generated_geometry_temperature", 0.35)),
        generated_geometry_samples=int(cfg["loss"].get("generated_geometry_samples", 1)),
        generated_surface_envelope_weight=float(cfg["loss"].get("generated_surface_envelope_weight", 0.0)),
        generated_distribution_quantile_weight=float(cfg["loss"].get("generated_distribution_quantile_weight", 0.0)),
        generated_feature_range_weight=float(cfg["loss"].get("generated_feature_range_weight", 0.0)),
        generated_surface_feature_match_weight=float(cfg["loss"].get("generated_surface_feature_match_weight", 0.0)),
        dataset_feature_geometry_weight=float(cfg["loss"].get("dataset_feature_geometry_weight", 0.0)),
        shape_feature_bound_padding=float(cfg["loss"].get("shape_feature_bound_padding", 0.0)),
        generated_distribution_feature_weights=cfg["loss"].get("generated_distribution_feature_weights", None),
        bounded_flow_space=bool(cfg["model"].get("bounded_flow_space", False)),
        use_dataset_flow_bounds=bool(cfg["model"].get("use_dataset_flow_bounds", True)),
        fix_parsec_te_labels=bool(cfg["model"].get("fix_parsec_te_labels", False)),
        latent_prior_clip=float(cfg["model"].get("latent_prior_clip", 0.0)),
        joint_source_latent_mode=str(cfg["model"].get("joint_source_latent_mode", "random")),
        latent_compact_weight=float(cfg["loss"].get("latent_compact_weight", 0.0)),
        latent_mmd_weight=float(cfg["loss"].get("latent_mmd_weight", 0.0)),
        shape_direct_weight=float(cfg["loss"].get("shape_direct_weight", 0.0)),
        shape_direct_mse_weight=float(cfg["loss"].get("shape_direct_mse_weight", 0.0)),
        shape_direct_geometry_weight=float(cfg["loss"].get("shape_direct_geometry_weight", 0.0)),
        shape_direct_coord_weight=float(cfg["loss"].get("shape_direct_coord_weight", 0.0)),
        shape_direct_keypoint_weight=float(cfg["loss"].get("shape_direct_keypoint_weight", 0.0)),
        shape_decoder_hidden=cfg["model"].get("shape_decoder_hidden"),
        shape_decoder_depth=int(cfg["model"].get("shape_decoder_depth", 5)),
        shape_decoder_bounded=bool(cfg["model"].get("shape_decoder_bounded", False)),
        shape_generation_blend=float(cfg["model"].get("shape_generation_blend", 0.0)),
        coord_direct_weight=float(cfg["loss"].get("coord_direct_weight", 0.0)),
        coord_direct_keypoint_weight=float(cfg["loss"].get("coord_direct_keypoint_weight", 0.0)),
        coord_decoder_hidden=cfg["model"].get("coord_decoder_hidden"),
        coord_decoder_depth=int(cfg["model"].get("coord_decoder_depth", 5)),
        coord_decoder_bounded=bool(cfg["model"].get("coord_decoder_bounded", True)),
        shape_raw_mean=arrays.shape_norm.mean.tolist(),
        shape_raw_std=arrays.shape_norm.std.tolist(),
        shape_feature_lower=shape_feature_lower,
        shape_feature_upper=shape_feature_upper,
    ).to(device)
    if bool(cfg["model"].get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        resume_strict = bool(cfg["train"].get("resume_strict", True)) if args.resume_strict is None else bool(args.resume_strict)
        state = ckpt["model"]
        skipped_shape_mismatch: list[str] = []
        if not resume_strict:
            current = model.state_dict()
            filtered = {}
            for key, value in state.items():
                if key in current and tuple(current[key].shape) == tuple(value.shape):
                    filtered[key] = value
                else:
                    skipped_shape_mismatch.append(key)
            state = filtered
        incompatible = model.load_state_dict(state, strict=resume_strict)
        if is_rank0():
            print(
                json.dumps(
                    {
                        "type": "resume",
                        "path": str(args.resume),
                        "strict": resume_strict,
                        "missing_keys": list(incompatible.missing_keys),
                        "unexpected_keys": list(incompatible.unexpected_keys),
                        "skipped_shape_mismatch": skipped_shape_mismatch[:64],
                        "skipped_shape_mismatch_count": len(skipped_shape_mismatch),
                    }
                )
            )
    teacher_checkpoint = cfg["loss"].get("aero_teacher_checkpoint")
    teacher_checkpoints = cfg["loss"].get("aero_teacher_checkpoints")
    if teacher_checkpoints is None:
        teacher_checkpoints = [teacher_checkpoint] if teacher_checkpoint else []
    teacher_weight = float(cfg["loss"].get("aero_teacher_weight", 0.0))
    if teacher_checkpoints and teacher_weight > 0:
        teachers = []
        for checkpoint_path in teacher_checkpoints:
            teacher_ckpt = torch.load(checkpoint_path, map_location=device)
            teacher_cfg = teacher_ckpt["config"]["model"]
            teacher_arch = str(teacher_cfg.get("arch", "residual_mlp")).strip().lower()
            if teacher_arch not in {"residual", "residual_mlp", "gated_residual", "gated_residual_mlp"}:
                raise ValueError(f"Unsupported frozen aero teacher architecture: {teacher_arch}")
            teacher = ResidualMLP(
                int(arrays.shape_vectors.shape[1]) + 2,
                3,
                int(teacher_cfg.get("hidden", 512)),
                int(teacher_cfg.get("depth", 5)),
                float(teacher_cfg.get("dropout", 0.0)),
            ).to(device)
            teacher_state = {
                ("out_norm." + key[len("norm.") :] if key.startswith("norm.") else key): value
                for key, value in teacher_ckpt["model"].items()
            }
            teacher.load_state_dict(teacher_state, strict=True)
            teachers.append(teacher)
        model.set_aero_teacher(
            teachers,
            weight=teacher_weight,
            temperature=float(cfg["loss"].get("aero_teacher_temperature", 0.30)),
            samples=int(cfg["loss"].get("aero_teacher_samples", 1)),
            component_weights=cfg["loss"].get("aero_teacher_weights", [1.0, 1.0, 1.0]),
            r2_weight=float(cfg["loss"].get("aero_teacher_r2_weight", 0.0)),
            physical_cd_weight=float(cfg["loss"].get("aero_teacher_physical_cd_weight", 0.0)),
            disagreement_weight=float(cfg["loss"].get("aero_teacher_disagreement_weight", 0.0)),
        )
        if is_rank0():
            print(json.dumps({"type": "aero_teacher", "checkpoints": list(map(str, teacher_checkpoints)), "weight": teacher_weight}))
    if bool(cfg["train"].get("freeze_flow", False)):
        for p in model.flow.parameters():
            p.requires_grad_(False)
        if is_rank0():
            frozen = sum(p.numel() for p in model.flow.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(json.dumps({"type": "freeze", "module": "flow", "frozen_params": frozen, "trainable_params": trainable}))
    scope_report = apply_train_scope(model, cfg["train"].get("scope", "all"))
    total_param_count = sum(p.numel() for p in model.parameters())
    if is_rank0():
        print(json.dumps(scope_report))
    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters remain after applying train.freeze_flow/train.scope")
    opt = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
        betas=(0.9, 0.95),
        **({"fused": True} if device.type == "cuda" and cfg["train"].get("fused_adamw", False) else {}),
    )
    grad_accum_steps = max(1, int(cfg["train"].get("grad_accum_steps", 1)))
    # Schedule warmup and decay in optimizer updates across accumulated batches.
    optimizer_steps_per_epoch = max(1, (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps)
    total_steps = int(cfg["train"].get("epochs", 1)) * optimizer_steps_per_epoch
    warmup = int(cfg["train"].get("warmup_steps", 500))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return max(1e-4, (step + 1) / max(1, warmup))
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    use_amp = bool(cfg["train"].get("amp", True)) and torch.cuda.is_available()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    log_path = out_dir / "metrics.jsonl"
    run_started_at_utc = datetime.now(timezone.utc).isoformat()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    run_wall_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    if is_rank0():
        run_start = {
            "type": "run_start",
            "started_at_utc": run_started_at_utc,
            "seed": int(base_seed),
            "world_size": int(world),
            "train_samples": int(len(train_ds)),
            "val_samples": int(len(val_ds)),
            "epochs_planned": int(cfg["train"]["epochs"]),
            "steps_planned": int(total_steps),
            "micro_batch_size": int(cfg["train"]["batch_size"]),
            "grad_accum_steps": int(grad_accum_steps),
            "effective_batch_size": int(cfg["train"]["batch_size"]) * int(grad_accum_steps) * int(world),
            "total_params": int(total_param_count),
            "trainable_params": int(sum(p.numel() for p in trainable_params)),
        }
        run_start.update(cuda_memory_gb(device))
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(run_start) + "\n")
    best_val = float("inf")
    best_epoch = -1
    bad_val_epochs = 0
    early_stop_patience = cfg["train"].get("early_stop_patience")
    early_stop_min_delta = float(cfg["train"].get("early_stop_min_delta", 0.0))
    global_step = 0
    from collections import deque

    log_every = max(1, int(cfg["train"].get("log_every", 100)))
    for epoch in range(int(cfg["train"]["epochs"])):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        running = deque(maxlen=log_every)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader):
            shape = batch["shape"].to(device, non_blocking=True).float()
            aero = batch["aero"].to(device, non_blocking=True).float()
            coords = batch.get("coords")
            coords = coords.to(device, non_blocking=True).float() if coords is not None else None
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(shape, aero, cycle=True, coords=coords)
            if not torch.isfinite(out.loss.detach()):
                bad_rec = {
                    "type": "nonfinite_loss",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": float(out.loss.detach().cpu()),
                    "forward_loss": float(out.forward_loss.detach().cpu()),
                    "flow_nll": float(out.flow_nll.detach().cpu()),
                    "cycle_loss": float(out.cycle_loss.detach().cpu()),
                    "anchor_cycle_loss": float(out.anchor_cycle_loss.detach().cpu()),
                    "condition_response_loss": float(out.condition_response_loss.detach().cpu()),
                    "internal_consistency_loss": float(out.internal_consistency_loss.detach().cpu()),
                    "geometry_loss": float(out.geometry_loss.detach().cpu()),
                    "distribution_loss": float(out.distribution_loss.detach().cpu()),
                    "direct_shape_loss": float(out.direct_shape_loss.detach().cpu()),
                    "direct_coord_loss": float(out.direct_coord_loss.detach().cpu()),
                    "aero_teacher_loss": float(out.aero_teacher_loss.detach().cpu()),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(bad_rec) + "\n")
                if bool(cfg["train"].get("skip_nonfinite_loss", False)):
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    continue
                raise FloatingPointError(json.dumps(bad_rec))
            group_start = (batch_index // grad_accum_steps) * grad_accum_steps
            # Normalize by the actual batch count in the final accumulation group.
            group_size = min(grad_accum_steps, len(train_loader) - group_start)
            scaler.scale(out.loss / float(group_size)).backward()
            should_step = ((batch_index + 1) % grad_accum_steps == 0) or (batch_index + 1 == len(train_loader))
            if should_step:
                grad_clip = cfg["train"].get("grad_clip", 1.0)
                if grad_clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                prev_scale = scaler.get_scale() if use_amp else None
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if not use_amp or scaler.get_scale() >= prev_scale:
                    sched.step()
            if is_rank0():
                running.append(tuple(value.detach() for value in (
                    out.loss, out.forward_loss, out.flow_nll, out.cycle_loss, out.anchor_cycle_loss,
                    out.swap_cycle_loss, out.condition_response_loss, out.internal_consistency_loss,
                    out.geometry_loss, out.distribution_loss, out.direct_shape_loss, out.direct_coord_loss,
                    out.aero_teacher_loss,
                )))
            if should_step:
                global_step += 1
            if should_step and is_rank0() and global_step % log_every == 0:
                arr = torch.stack([torch.stack(row) for row in running]).detach().float().cpu().numpy().astype(np.float64)
                rec = {
                    "type": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": float(arr[:, 0].mean()),
                    "forward_loss": float(arr[:, 1].mean()),
                    "flow_nll": float(arr[:, 2].mean()),
                    "cycle_loss": float(arr[:, 3].mean()),
                    "anchor_cycle_loss": float(arr[:, 4].mean()),
                    "swap_cycle_loss": float(arr[:, 5].mean()),
                    "condition_response_loss": float(arr[:, 6].mean()),
                    "internal_consistency_loss": float(arr[:, 7].mean()),
                    "geometry_loss": float(arr[:, 8].mean()),
                    "distribution_loss": float(arr[:, 9].mean()),
                    "direct_shape_loss": float(arr[:, 10].mean()),
                    "direct_coord_loss": float(arr[:, 11].mean()),
                    "aero_teacher_loss": float(arr[:, 12].mean()),
                    "lr": float(sched.get_last_lr()[0]),
                    "sec": time.time() - t0,
                }
                mem_gb = available_memory_gb()
                if mem_gb is not None:
                    rec["mem_available_gb"] = float(mem_gb)
                rec.update(cuda_memory_gb(device))
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        if is_rank0():
            val_inverse_cycle = bool(cfg["train"].get("val_inverse_cycle", False))
            requested_selection_metric = str(cfg["train"].get("selection_metric", "forward")).strip().lower()
            deterministic_flow_validation = requested_selection_metric in {
                "flow",
                "flow_loss",
                "flow_matching_loss",
                "generation_loss",
            }
            if deterministic_flow_validation:
                cuda_devices = []
                if device.type == "cuda":
                    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
                with torch.random.fork_rng(devices=cuda_devices, enabled=True):
                    validation_seed = int(cfg["train"].get("flow_validation_seed", 20260812))
                    torch.manual_seed(validation_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(validation_seed)
                    val_metrics = evaluate(
                        model.module if distributed else model,
                        val_loader,
                        arrays,
                        device,
                        max_batches=cfg["train"].get("max_eval_batches"),
                        inverse_cycle=val_inverse_cycle,
                        inverse_temperature=float(cfg["train"].get("val_inverse_temperature", 0.35)),
                        generation_geometry=bool(cfg["train"].get("val_generation_geometry", False)),
                    )
            else:
                if val_inverse_cycle:
                    seed_everything(base_seed + 100000 + epoch)
                val_metrics = evaluate(
                    model.module if distributed else model,
                    val_loader,
                    arrays,
                    device,
                    max_batches=cfg["train"].get("max_eval_batches"),
                    inverse_cycle=val_inverse_cycle,
                    inverse_temperature=float(cfg["train"].get("val_inverse_temperature", 0.35)),
                    generation_geometry=bool(cfg["train"].get("val_generation_geometry", False)),
                )
            val_metrics.update({"type": "val", "epoch": epoch, "step": global_step})
            mem_gb = available_memory_gb()
            if mem_gb is not None:
                val_metrics["mem_available_gb"] = float(mem_gb)
            val_metrics.update(cuda_memory_gb(device))
            selection_metric = str(cfg["train"].get("selection_metric", "forward")).strip().lower()
            if selection_metric in {"inverse", "inverse_cycle"}:
                score = weighted_score(val_metrics, "inverse_cycle_")
            elif selection_metric in {"internal_consistency", "internal_consistency_r2", "inverse_cycle_r2"}:
                selection_metric = "internal_consistency"
                score = -mean_r2_score(val_metrics, "inverse_cycle_")
            elif selection_metric in {"internal_consistency_min", "internal_consistency_min_r2", "inverse_cycle_min_r2"}:
                selection_metric = "internal_consistency_min_r2"
                score = -min_r2_score(val_metrics, "inverse_cycle_")
            elif selection_metric == "combined":
                score = 0.5 * weighted_score(val_metrics) + 0.5 * weighted_score(val_metrics, "inverse_cycle_")
            elif selection_metric in {"combined_geometry", "geometry_combined"}:
                geom = float(val_metrics.get("generation_geometry_loss", 0.0))
                geom_weight = float(cfg["train"].get("selection_geometry_weight", 0.5))
                score = 0.45 * weighted_score(val_metrics) + 0.45 * weighted_score(val_metrics, "inverse_cycle_") + geom_weight * geom
            elif selection_metric in {"generation_geometry", "geometry"}:
                selection_metric = "generation_geometry"
                score = float(val_metrics.get("generation_geometry_loss", float("inf")))
            elif selection_metric in {"flow", "flow_loss", "flow_matching_loss", "generation_loss"}:
                selection_metric = "flow_matching_loss"
                score = float(val_metrics.get("flow_matching_loss", float("inf")))
            elif selection_metric in {"forward_mean_r2", "mean_r2"}:
                selection_metric = "forward_mean_r2"
                score = -mean_r2_score(val_metrics)
            elif selection_metric in {"forward_min_r2", "min_r2"}:
                selection_metric = "forward_min_r2"
                score = -min_r2_score(val_metrics)
            elif selection_metric in {"forward_cd_guard_min_r2", "cd_guard_min_r2"}:
                selection_metric = "forward_cd_guard_min_r2"
                score = -cd_guarded_min_r2_score(
                    val_metrics,
                    cd_floor=float(cfg["train"].get("selection_cd_floor", 0.94)),
                    penalty=float(cfg["train"].get("selection_cd_penalty", 5.0)),
                )
            elif selection_metric in {"forward_cm_r2", "cm_r2"}:
                selection_metric = "forward_cm_r2"
                score = -float(val_metrics.get("cm_r2", float("-inf")))
            elif selection_metric in {"forward_log_cd_r2", "log_cd_r2"}:
                selection_metric = "forward_log_cd_r2"
                score = -float(val_metrics.get("log_cd_r2", float("-inf")))
            elif selection_metric in {"forward_min_log_cd_r2", "min_log_cd_r2"}:
                selection_metric = "forward_min_log_cd_r2"
                score = -min(
                    float(val_metrics.get("cl_r2", float("-inf"))),
                    float(val_metrics.get("log_cd_r2", float("-inf"))),
                    float(val_metrics.get("cm_r2", float("-inf"))),
                )
            elif selection_metric in {"forward_guarded_cm_r2", "guarded_cm_r2"}:
                selection_metric = "forward_guarded_cm_r2"
                score = -guarded_cm_r2_score(
                    val_metrics,
                    cl_floor=float(cfg["train"].get("selection_cl_floor", 0.90)),
                    cd_floor=float(cfg["train"].get("selection_cd_floor", 0.90)),
                    cl_penalty=float(cfg["train"].get("selection_cl_penalty", 2.0)),
                    cd_penalty=float(cfg["train"].get("selection_cd_penalty", 2.0)),
                )
            elif selection_metric in {"teacher_generated_mean_r2", "aero_teacher_mean_r2"}:
                selection_metric = "teacher_generated_mean_r2"
                score = -mean_r2_score(val_metrics, "teacher_generated_")
            elif selection_metric in {"teacher_generated_min_r2", "aero_teacher_min_r2"}:
                selection_metric = "teacher_generated_min_r2"
                score = -min_r2_score(val_metrics, "teacher_generated_")
            else:
                selection_metric = "forward"
                score = weighted_score(val_metrics)
            val_metrics["selection_metric"] = selection_metric
            val_metrics["selection_score"] = float(score)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(val_metrics) + "\n")
            bare = model.module if distributed else model
            # Save the column order and normalization required to interpret the weights.
            ckpt = {
                "model": bare.state_dict(),
                "epoch": epoch,
                "step": global_step,
                "config": cfg,
                "shape_columns": arrays.shape_columns,
                "aero_columns": arrays.aero_columns,
                "normalization": {
                    "shape": {"mean": arrays.shape_norm.mean.tolist(), "std": arrays.shape_norm.std.tolist()},
                    "aero": {"mean": arrays.aero_norm.mean.tolist(), "std": arrays.aero_norm.std.tolist()},
                },
                "metrics": val_metrics,
            }
            torch.save(ckpt, out_dir / "last.pt")
            if score < best_val - early_stop_min_delta:
                best_val = score
                best_epoch = int(epoch)
                bad_val_epochs = 0
                torch.save(ckpt, out_dir / "best.pt")
                if bool(cfg["train"].get("save_best_snapshots", True)):
                    snapshot_name = f"best_epoch{int(epoch):03d}_step{int(global_step):07d}.pt"
                    torch.save(ckpt, out_dir / snapshot_name)
            else:
                bad_val_epochs += 1
            print(json.dumps(val_metrics, indent=2))
            if early_stop_patience not in (None, "", False) and bad_val_epochs >= int(early_stop_patience):
                stop_rec = {
                    "type": "early_stop",
                    "epoch": epoch,
                    "step": global_step,
                    "best_score": float(best_val),
                    "bad_val_epochs": int(bad_val_epochs),
                    "patience": int(early_stop_patience),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(stop_rec) + "\n")
                print(json.dumps(stop_rec, indent=2))
                break
        if distributed:
            torch.distributed.barrier()

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    if is_rank0():
        run_summary = {
            "type": "run_end",
            "started_at_utc": run_started_at_utc,
            "ended_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_sec": float(time.perf_counter() - run_wall_start),
            "epochs_completed": int(epoch + 1),
            "global_step": int(global_step),
            "best_selection_score": float(best_val),
            "best_epoch": int(best_epoch),
            "selection_metric": str(cfg["train"].get("selection_metric", "forward")),
            "seed": int(base_seed),
            "world_size": int(world),
            "train_samples": int(len(train_ds)),
            "val_samples": int(len(val_ds)),
            "total_params": int(total_param_count),
            "trainable_params": int(sum(p.numel() for p in trainable_params)),
        }
        mem_gb = available_memory_gb()
        if mem_gb is not None:
            run_summary["mem_available_gb"] = float(mem_gb)
        run_summary.update(cuda_memory_gb(device))
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(run_summary) + "\n")
        (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
