"""Calibrate V4-Hydra's value tower from G4VCAL01 shards with zero policy drift."""
from __future__ import annotations

import argparse
import glob
import json
import struct
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from mirror_v4 import MirrorV4
from models_v4 import G4HydraSimBaNet, expected_file_bytes
from train_g4_fastroll import (
    OBS_FIELDS,
    add_runtime_args,
    check_output_paths,
    load_hydra,
    mirrored_batch,
    save_checkpoint,
    training_device,
)

SHARD_HEADER = struct.Struct("<8s4i")
VALCAL_DTYPE = np.dtype([
    ("self_obs", "<f4", (272,)),
    ("bul_obs", "<f4", (10, 28)),
    ("bul_mask", "<f4", (10,)),
    ("wdl_target", "<f4", (3,)),
    ("search_value", "<f4"),
    ("is_close", "u1"),
    ("is_searched", "u1"),
    ("ply", "<u2"),
])
assert VALCAL_DTYPE.itemsize == 2268
VALUE_PREFIXES = ("value_tower.", "val_wdl.", "val_legacy.")


class MappedShards:
    """Index multiple read-only ABI shards, copying only the selected minibatch."""

    def __init__(self, patterns: list[str], magic: bytes,
                 dtype_for: Callable[[tuple[int, int, int]], np.dtype]) -> None:
        paths = {}
        for pattern in patterns:
            matches = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern, recursive=True))
            if not matches:
                raise ValueError(f"No matching shards: {pattern}")
            paths.update((Path(match).resolve(), None) for match in matches)
        self.paths = list(paths)
        self.maps = []
        self.dimensions = None
        for path in self.paths:
            with path.open("rb") as f:
                raw = f.read(SHARD_HEADER.size)
            if len(raw) != SHARD_HEADER.size:
                raise ValueError(f"{path}: truncated shard header")
            tag, d0, d1, d2, declared = SHARD_HEADER.unpack(raw)
            if tag != magic:
                raise ValueError(f"{path}: expected magic {magic!r}, got {tag!r}")
            dims = (d0, d1, d2)
            dtype = dtype_for(dims)
            size = path.stat().st_size - SHARD_HEADER.size
            count, remainder = divmod(size, dtype.itemsize)
            if size < 0 or remainder or declared not in (0, count):
                raise ValueError(f"{path}: payload length does not match the shard layout or record count")
            if count == 0:
                continue
            if self.dimensions is not None and self.dimensions != dims:
                raise ValueError(f"{path}: cannot combine shard dimensions {dims} and {self.dimensions}")
            self.dimensions = dims
            self.maps.append(np.memmap(path, mode="r", dtype=dtype, offset=SHARD_HEADER.size, shape=(count,)))
        if not self.maps:
            raise ValueError("No records in the supplied shards")
        self.ends = np.cumsum([len(m) for m in self.maps])
        self.starts = np.r_[0, self.ends[:-1]]

    def __len__(self) -> int:
        return int(self.ends[-1])

    def batch(self, indices: np.ndarray) -> np.ndarray:
        source = np.searchsorted(self.ends, indices, side="right")
        distinct = np.unique(source)
        if len(distinct) == 1:
            shard = distinct[0]
            return self.maps[shard][indices - self.starts[shard]]
        rows = np.empty(len(indices), dtype=self.maps[0].dtype)
        for shard in distinct:
            mask = source == shard
            rows[mask] = self.maps[shard][indices[mask] - self.starts[shard]]
        return rows


def validation_split(count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if count < 2:
        raise ValueError("At least two records are required for separate training and validation")
    # The collector ABI has no game identifier. Split by record across all input shards.
    indices = rng.permutation(count)
    n_val = max(1, round(0.10 * count))
    return indices[n_val:], np.sort(indices[:n_val])


def batch_indices(indices: np.ndarray, batch_size: int):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def shard_tensor(rows: np.ndarray, field: str, device: torch.device, dtype=np.float32) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rows[field], dtype=dtype)).to(device)


def valcal_dtype(dimensions: tuple[int, int, int]) -> np.dtype:
    if dimensions != (272, 10, 28):
        raise ValueError(f"Unexpected G4VCAL01 observation dimensions {dimensions}")
    return VALCAL_DTYPE


def targets(rows: np.ndarray, device: torch.device, blend: float) -> torch.Tensor:
    outcome = shard_tensor(rows, "wdl_target", device)
    if blend == 0:
        return outcome
    utility = shard_tensor(rows, "search_value", device).clamp(-1, 1)
    # Retain as much of the outcome's draw mass as the searched utility permits.
    draw = torch.minimum(outcome[:, 1], 1 - utility.abs())
    search_wdl = torch.stack(((1 - draw + utility) / 2, draw, (1 - draw - utility) / 2), dim=-1)
    searched = shard_tensor(rows, "is_searched", device).bool()
    return torch.lerp(outcome, search_wdl, (searched * blend).unsqueeze(-1))


@torch.no_grad()
def evaluate(model: G4HydraSimBaNet, data: MappedShards, val: np.ndarray,
             batch_size: int, device: torch.device) -> dict:
    # Multiclass Brier score, top-label ECE (15 equal-width bins), and utility EV.
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    bins = torch.zeros((3, 15), dtype=torch.float64, device=device)
    for ix in batch_indices(val, batch_size):
        rows = data.batch(ix)
        obs = tuple(shard_tensor(rows, field, device) for field in OBS_FIELDS)
        outcome = shard_tensor(rows, "wdl_target", device)
        logits, _, _ = model.forward_value_only(*obs)
        logp = logits.log_softmax(-1)
        p = logp.exp()
        confidence, label = p.max(-1)
        correct = label == outcome.argmax(-1)
        bin_id = (confidence * 15).long().clamp(max=14)
        bins.scatter_add_(1, bin_id.expand(3, -1),
                          torch.stack((torch.ones_like(confidence), confidence, correct)).double())
        utility = outcome[:, 0] - outcome[:, 2]
        error = utility - (p[:, 0] - p[:, 2])
        totals += torch.stack((
            -(outcome * logp).sum(dtype=torch.float64),
            (p - outcome).square().sum(dtype=torch.float64),
            utility.sum(dtype=torch.float64), utility.square().sum(dtype=torch.float64),
            error.sum(dtype=torch.float64), error.square().sum(dtype=torch.float64),
        ))
    nll, brier, y, y2, e, e2 = (totals / len(val)).tolist()
    ece = (bins[1] - bins[2]).abs().sum().item() / len(val)
    return {"wdl_ce": nll, "brier": brier, "ece": ece,
            "evW": 1 - max(0.0, e2 - e * e) / max(1e-6, y2 - y * y)}


def value_snapshot(model: G4HydraSimBaNet) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(VALUE_PREFIXES)}


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 2 or args.batch_size % 2 or args.lr <= 0:
        raise ValueError("Use positive --epochs and --lr, and an even --batch-size >= 2")
    if not 0 <= args.search_blend <= 1:
        raise ValueError("--search-blend must be in [0, 1]")
    data = MappedShards(args.shards, b"G4VCAL01", valcal_dtype)
    check_output_paths(args.out_pt, args.out_v4net4, args.ckpt, *data.paths)
    device = training_device(args)
    rng = np.random.default_rng(args.seed)
    training, val = validation_split(len(data), rng)
    print(f"[ValCal] {len(data):,} records, {len(training):,} train, {len(val):,} validation", flush=True)
    model = load_hydra(args.ckpt, device)
    frozen = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith(VALUE_PREFIXES)}
    params = []
    for name, param in model.named_parameters():
        if name.startswith(VALUE_PREFIXES):
            params.append(param.requires_grad_(True))
    for block in model.value_tower:
        block.qat_enabled = args.qat

    check_rows = data.batch(val[:min(256, args.batch_size)])
    mirror = MirrorV4(device)
    check_obs = mirrored_batch(mirror, tuple(shard_tensor(check_rows, field, device) for field in OBS_FIELDS))
    with torch.no_grad():
        pol_before = model.forward_policy_only(*check_obs)
    before = evaluate(model, data, val, args.batch_size, device)
    print(f"[ValCal before] {json.dumps(before)}", flush=True)
    best = before
    best_value = value_snapshot(model)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.05 * args.lr)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        for ix in batch_indices(training, args.batch_size // 2):
            rows = data.batch(ix)
            obs = mirrored_batch(mirror, tuple(shard_tensor(rows, field, device) for field in OBS_FIELDS))
            wdl_target = targets(rows, device, args.search_blend).repeat(2, 1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                with torch.no_grad():
                    stem = model.encode_stem(*obs)
                wdl, legacy = model.heads_value(model.value_trunk(stem))
            ce = -(wdl_target * wdl.log_softmax(-1)).sum(-1).mean()
            legacy_target = wdl_target[:, 0] - wdl_target[:, 2]
            loss = ce + 0.1 * F.mse_loss(legacy, legacy_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for block in model.value_tower:
                block.project_hypersphere_()
        schedule.step()
        metrics = evaluate(model, data, val, args.batch_size, device)
        print(f"[ValCal {epoch}/{args.epochs}] {json.dumps(metrics)}", flush=True)
        if metrics["wdl_ce"] < best["wdl_ce"]:
            best = metrics
            best_value = value_snapshot(model)

    model.load_state_dict(best_value, strict=False)
    param_drift = torch.stack([
        (v - frozen[k]).abs().max() for k, v in model.state_dict().items() if k in frozen
    ]).max().item()
    with torch.no_grad():
        logit_drift = (model.forward_policy_only(*check_obs) - pol_before).abs().max().item()
    if param_drift != 0.0 or logit_drift != 0.0:
        raise AssertionError(f"ValCal policy drift: parameters={param_drift}, logits={logit_drift}")
    print(f"[ValCal] policy param drift={param_drift:.4f}, logit drift={logit_drift:.4f}", flush=True)

    params_exported = model.export_v4net4_bin(args.out_v4net4)
    if args.out_v4net4.stat().st_size != expected_file_bytes(512, 2, 2, 2):
        raise AssertionError("Unexpected V4-Hydra export size")
    result = {"before_val": before, "after_val": best, "policy_param_drift": param_drift,
              "policy_logit_drift": logit_drift, "exported_params": params_exported}
    save_checkpoint(args.out_pt, {"model": model.cpu().state_dict(), "model_config": model.config(),
                                  "value_qat": args.qat, "metrics": result})
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True, help="Frozen V4-Hydra .pt or .v4net4")
    p.add_argument("--shards", nargs="+", action="extend", required=True, help="G4VCAL01 paths or glob patterns")
    p.add_argument("--out-pt", type=Path, required=True)
    p.add_argument("--out-v4net4", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8192, help="Total seats after 2x mirror augmentation")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--search-blend", type=float, default=0.0, help="Searched-record target interpolation weight")
    p.add_argument("--qat", action="store_true", help="Enable W8A8 fake quantization in the value tower")
    add_runtime_args(p)
    print(json.dumps(train(p.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
