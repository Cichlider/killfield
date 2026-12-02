"""Train the anti-symmetric V4QMAT02 joint-action head from G4QDAT01 shards."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models_v4 import G4JointQHead
from train_g4_fastroll import add_runtime_args, check_output_paths, save_checkpoint, training_device
from train_g4_valcal import MappedShards, batch_indices, shard_tensor, validation_split

NUM_ACTIONS = 18
CANDIDATES = 8
RANK = 16


def qdata_dtype(dimensions: tuple[int, int, int]) -> np.dtype:
    hidden, k, actions = dimensions
    if hidden not in (256, 512) or k != CANDIDATES or actions != NUM_ACTIONS:
        raise ValueError(f"Unexpected G4QDAT01 dimensions {dimensions}")
    return np.dtype([
        ("h_val_0", "<f4", (hidden,)),
        ("h_val_1", "<f4", (hidden,)),
        ("row_actions", "<i4", (k,)),
        ("col_actions", "<i4", (k,)),
        ("q_seat0", "<f4", (k, k)),
        ("valid_mask", "<f4", (k, k)),
    ])


def unpack_batch(rows: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    mask = rows["valid_mask"] > 0.5
    row_actions = rows["row_actions"]
    col_actions = rows["col_actions"]
    for ids, used in ((row_actions, mask.any(axis=2)), (col_actions, mask.any(axis=1))):
        if np.any(used & ((ids < 0) | (ids >= NUM_ACTIONS))):
            raise ValueError("G4QDAT01 contains an out-of-range action for an evaluated cell")
    mask = torch.from_numpy(mask).to(device)
    target = shard_tensor(rows, "q_seat0", device).masked_fill(~mask, 0)
    return (
        shard_tensor(rows, "h_val_0", device),
        shard_tensor(rows, "h_val_1", device),
        shard_tensor(rows, "row_actions", device, dtype=np.int64).masked_fill(~mask.any(dim=2), 0),
        shard_tensor(rows, "col_actions", device, dtype=np.int64).masked_fill(~mask.any(dim=1), 0),
        target, mask,
    )


def candidate_values(full: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(len(full), device=full.device)[:, None, None]
    return full[batch, rows[:, :, None], cols[:, None, :]].float()


def row_pairs(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Compare each unordered row pair by both masked minimax and mean payoff."""
    counts = mask.sum(-1)
    valid = counts > 0
    counts = counts.clamp_min(1)
    pair_mask = (valid.unsqueeze(2) & valid.unsqueeze(1)).triu(diagonal=1)

    def differences(q):
        mean = q.masked_fill(~mask, 0).sum(-1) / counts
        worst = q.masked_fill(~mask, torch.inf).amin(-1).masked_fill(~valid, 0)
        values = torch.stack((worst, mean))
        return values.unsqueeze(-1) - values.unsqueeze(-2)

    delta_target = differences(target)
    return differences(pred), delta_target, pair_mask.unsqueeze(0) & (delta_target.abs() > 1e-6)


def objective(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Upweight the best seat-0 row per column and best seat-1 column per row.
    col_max = target.masked_fill(~mask, -torch.inf).amax(dim=1, keepdim=True)
    row_min = target.masked_fill(~mask, torch.inf).amin(dim=2, keepdim=True)
    weight = mask * (1.0 + ((target == col_max) | (target == row_min)))
    huber = F.smooth_l1_loss(pred, target, beta=0.2, reduction="none")
    mse = (pred - target).square()
    regression = ((huber + 0.25 * mse) * weight).sum() / weight.sum().clamp_min(1)

    pred_delta, target_delta, comparable = row_pairs(pred, target, mask)
    pair_loss = F.softplus(-target_delta.sign() * pred_delta / 0.1)
    ranking = (pair_loss * comparable).sum() / comparable.sum().clamp_min(1)
    return regression + 0.1 * ranking


@torch.no_grad()
def evaluate(model: G4JointQHead, data: MappedShards, val: np.ndarray,
             batch_size: int, device: torch.device) -> dict:
    totals = torch.zeros(7, dtype=torch.float64, device=device)
    swap_err = torch.zeros((), device=device)
    for ix in batch_indices(val, batch_size):
        h0, h1, rows, cols, target, mask = unpack_batch(data.batch(ix), device)
        full = model(h0, h1)
        swap_err = torch.maximum(swap_err, (full + model(h1, h0).transpose(1, 2)).abs().max())
        pred = candidate_values(full, rows, cols)
        diff = (pred - target).masked_fill(~mask, 0)
        dp, dy, pairs = row_pairs(pred, target, mask)
        correct = ((dp * dy > 0) & pairs).sum(dim=(1, 2, 3))
        compared = pairs.sum(dim=(1, 2, 3))
        totals += torch.cat((torch.stack((diff.abs().sum(dtype=torch.float64),
                                         diff.square().sum(dtype=torch.float64), mask.sum())), correct, compared))
    ae, se, count, correct_min, correct_mean, n_min, n_mean = totals.tolist()
    if count == 0:
        raise ValueError("G4QDAT01 holdout has no evaluated cells")
    return {"mae": ae / count, "rmse": math.sqrt(se / count),
            "row_rank_acc%": 100 * (correct_min + correct_mean) / max(1, n_min + n_mean),
            "minimax_rank_acc%": 100 * correct_min / max(1, n_min),
            "mean_rank_acc%": 100 * correct_mean / max(1, n_mean),
            "row_rank_pairs": int(n_min + n_mean), "swap_err": swap_err.item()}


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("--epochs, --batch-size and --lr must be positive")
    data = MappedShards(args.shards, b"G4QDAT01", qdata_dtype)
    check_output_paths(args.out_pt, args.out_v4qmat, *data.paths)
    hidden = data.dimensions[0]
    device = training_device(args)
    rng = np.random.default_rng(args.seed)
    training, val = validation_split(len(data), rng)
    print(f"[Q-head] H={hidden}, {len(data):,} roots, {len(training):,} train, {len(val):,} validation", flush=True)
    model = G4JointQHead(hidden_dim=hidden, num_actions=NUM_ACTIONS, rank=RANK).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.05 * args.lr)
    before = evaluate(model, data, val, args.batch_size, device)
    print(f"[Q-head before] {json.dumps(before)}", flush=True)
    best = before
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        for ix in batch_indices(training, args.batch_size):
            h0, h1, rows, cols, target, mask = unpack_batch(data.batch(ix), device)
            # Reversing seats exposes the opposing player's row rankings to the same loss.
            if rng.random() < 0.5:
                h0, h1, rows, cols = h1, h0, cols, rows
                target, mask = -target.transpose(1, 2), mask.transpose(1, 2)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                full = model(h0, h1)
            loss = objective(candidate_values(full, rows, cols), target, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        metrics = evaluate(model, data, val, args.batch_size, device)
        print(f"[Q-head {epoch}/{args.epochs}] {json.dumps(metrics)}", flush=True)
        if metrics["mae"] < best["mae"]:
            best = metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if best["swap_err"] != 0.0:
        raise AssertionError(f"V4QMAT02 swap_err={best['swap_err']!r}, expected exactly 0.0")
    exported = model.export_v4qmat02(args.out_v4qmat)
    result = {"before_val": before, "after_val": best, "exported_params": exported}
    save_checkpoint(args.out_pt, {"hidden_dim": hidden, "num_actions": NUM_ACTIONS, "rank": RANK,
                                  "qhead": model.cpu().state_dict(), "metrics": result})
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", nargs="+", action="extend", required=True, help="G4QDAT01 paths or glob patterns")
    p.add_argument("--out-pt", type=Path, required=True)
    p.add_argument("--out-v4qmat", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-3)
    add_runtime_args(p)
    print(json.dumps(train(p.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
