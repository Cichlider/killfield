"""Distill V4-FastRoll online from a frozen V4-Hydra policy on VecEnvV4."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from env_bridge_v4 import VecEnvV4
from mirror_v4 import MirrorV4
from models_v4 import G4HydraSimBaNet, build_fastroll

OBS_FIELDS = ("self_obs", "bul_obs", "bul_mask")
ROLLOUT_TICKS = 64


def training_device(args: argparse.Namespace) -> torch.device:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    # Exact W8A8 dots need FP32 matmuls outside BF16 autocast.
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA device with BF16 support")
    return device


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA when available")
    parser.add_argument("--bf16", action="store_true", help="Use CUDA BF16 autocast for float GEMMs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=4)


def load_hydra(path: Path, device: torch.device) -> G4HydraSimBaNet:
    """Read the FP32 root model, preferring EMA weights in PPG checkpoints."""
    if path.suffix.lower() == ".v4net4":
        model = G4HydraSimBaNet.from_v4net4_bin(path)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload.get("ema_model")
        if state is None:
            state = payload.get("model", payload)
        config = payload.get("model_config") or {
            "act_kind": payload.get("args", {}).get("act_kind", 0),
        }
        model = G4HydraSimBaNet(**config)
        model.load_state_dict(state)
    shape = (model.hidden_dim, model.stem_blocks, model.policy_blocks, model.value_blocks)
    if shape != (512, 2, 2, 2):
        raise ValueError(f"{path}: expected V4-Hydra-SimBa (512, 2+2+2), got {shape}")
    return model.to(device).eval().requires_grad_(False)


def mirrored_batch(mirror: MirrorV4, obs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    s, b, m = obs
    s_m, b_m = mirror.mirror_obs(s, b)
    return torch.cat((s, s_m)), torch.cat((b, b_m)), torch.cat((m, m))


def check_output_paths(out_pt: Path, out_bin: Path, *sources: Path) -> None:
    outputs = (out_pt.resolve(), out_bin.resolve())
    if outputs[0] == outputs[1] or set(outputs).intersection(p.resolve() for p in sources):
        raise ValueError("Checkpoint and binary outputs must be distinct from each other and the inputs")


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def start_env(args: argparse.Namespace, num_envs: int, seed: int, device: torch.device) -> VecEnvV4:
    env = VecEnvV4(num_envs, min(num_envs, args.num_threads), master_seed=seed,
                   dll_path=args.dll, pin_memory=device.type == "cuda")
    try:
        env.set_curriculum(close_snap_prob=0.25, close_synth_prob=0.20)
        env.reset(seed)
    except Exception:
        env.close()
        raise
    return env


class TeacherRollout:
    """Reusable device buffers for full-precision observations and teacher targets."""

    def __init__(self, env: VecEnvV4, teacher: G4HydraSimBaNet, banks: int,
                 device: torch.device, seed: int) -> None:
        self.env = env
        self.teacher = teacher
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.bank = 0
        # One bank holds env.num_envs seats (two seats per game).
        seats = banks * env.num_envs
        self.obs = tuple(torch.empty((seats, *getattr(env, key).shape[2:]), device=device)
                         for key in OBS_FIELDS)
        self.targets = tuple(torch.empty((seats, *shape), device=device) for shape in ((18,), (3,), ()))

    @torch.no_grad()
    def collect(self, banks: int, bf16: bool) -> int:
        seats = self.env.num_envs
        for slot in range(banks):
            bank = self.bank
            sl = slice(slot * seats, (slot + 1) * seats)
            view = self.env.bank_view(bank)
            obs = tuple(buf[sl] for buf in self.obs)
            for buf, key in zip(obs, OBS_FIELDS):
                buf.copy_(torch.from_numpy(view[key]).reshape_as(buf), non_blocking=True)

            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16):
                logits, wdl, legacy = self.teacher.forward_rollout(*obs)
            for buf, target in zip(self.targets, (logits, wdl, legacy)):
                buf[sl].copy_(target)

            # Sample each seat from the temperature mixture. Distillation uses the raw logits.
            temp = torch.where(torch.rand((seats, 1), device=self.device, generator=self.rng) < 0.70,
                               0.7, 1.3)
            # Exponential races sample the categorical softmax without a CUDA host-side check.
            noise = torch.empty_like(logits).exponential_(generator=self.rng)
            actions = (logits / temp - noise.log()).argmax(dim=1)
            actions = actions.reshape(self.env.half, 2).to(torch.int32).cpu().numpy()
            self.env.wait()
            self.env.step_bank_async(bank, actions)
            self.bank = 1 - bank
        self.env.wait()
        return banks * seats


@torch.no_grad()
def holdout_metrics(student: G4HydraSimBaNet, holdout: TeacherRollout, batch_size: int) -> dict:
    """Measure teacher agreement in deployment QAT mode on a fixed FP32 teacher holdout."""
    old_qat = student.qat_enabled
    totals = torch.zeros(4, device=holdout.device, dtype=torch.float64)
    count = len(holdout.obs[0])
    try:
        for start in range(0, count, batch_size):
            sl = slice(start, start + batch_size)
            obs = tuple(buf[sl] for buf in holdout.obs)
            t_pol, t_wdl, _ = (buf[sl] for buf in holdout.targets)
            student.qat_enabled = False
            fp_pol = student.forward_policy_only(*obs)
            student.qat_enabled = True
            pol, wdl, _ = student.forward_rollout(*obs)
            totals += torch.stack((
                (pol.argmax(-1) == t_pol.argmax(-1)).sum(),
                F.kl_div(pol.log_softmax(-1), t_pol.log_softmax(-1), reduction="sum", log_target=True),
                (wdl.softmax(-1) - t_wdl.softmax(-1)).abs().mean(dim=-1).sum(),
                (pol.argmax(-1) == fp_pol.argmax(-1)).sum(),
            ))
    finally:
        student.qat_enabled = old_qat
    top1, kl, mae, qat_fp32 = (totals / count).tolist()
    return {"top1_match%": 100 * top1, "kl_pol": kl, "wdl_mae": mae,
            "qat_vs_fp32_top1%": 100 * qat_fp32}


def train(args: argparse.Namespace) -> dict:
    check_output_paths(args.out_pt, args.out_v4net4, args.teacher)
    if args.num_envs < 2 or args.num_envs % 2 or args.num_threads < 1:
        raise ValueError("--num-envs must be even and >= 2, and --num-threads must be positive")
    if args.total_frames < 1 or args.batch_size < 2 or args.batch_size % 2 or args.lr <= 0:
        raise ValueError("Use positive --total-frames and --lr, and an even --batch-size >= 2")
    device = training_device(args)
    # A bank step is indivisible. Round the final frame budget to the next bank boundary.
    bank_steps = math.ceil(args.total_frames / (args.num_envs // 2))
    # Split tiny smoke runs into at least two optimizer steps so both stages execute.
    batch = min(args.batch_size // 2, bank_steps * args.num_envs // 2)
    capacity = 2 * ROLLOUT_TICKS
    chunks = [min(capacity, bank_steps - start) for start in range(0, bank_steps, capacity)]
    total_steps = sum(math.ceil(banks * args.num_envs / batch) for banks in chunks)
    fp_steps = min(total_steps - 1, round(0.70 * total_steps))
    qat_steps = total_steps - fp_steps

    teacher = load_hydra(args.teacher, device)
    student = build_fastroll(teacher.act_kind).to(device)
    student.obs_mean.copy_(teacher.obs_mean)
    student.obs_inv_std.copy_(teacher.obs_inv_std)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    mirror = MirrorV4(device)

    holdout_seed = args.seed ^ 0x45A1B39C
    eval_env = start_env(args, min(64, args.num_envs), holdout_seed, device)
    try:
        holdout = TeacherRollout(eval_env, teacher, ROLLOUT_TICKS, device, holdout_seed)
        holdout.collect(ROLLOUT_TICKS, bf16=False)
    finally:
        eval_env.close()
    before = holdout_metrics(student, holdout, batch)
    print(f"[FastRoll initial INT8 holdout] {json.dumps(before)}", flush=True)
    print(f"[FastRoll] float steps={fp_steps}, QAT steps={qat_steps}", flush=True)

    step = frames = 0
    env = start_env(args, args.num_envs, args.seed, device)
    start = time.perf_counter()
    try:
        rollout = TeacherRollout(env, teacher, max(chunks), device, args.seed)
        for chunk, banks in enumerate(chunks, start=1):
            n = rollout.collect(banks, args.bf16)
            for ix in torch.randperm(n, device=device).split(batch):
                if step == fp_steps:
                    student.qat_enabled = True
                if student.qat_enabled:
                    progress = (step - fp_steps) / max(qat_steps - 1, 1)
                    optimizer.param_groups[0]["lr"] = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * progress))
                obs = mirrored_batch(mirror, tuple(buf[ix] for buf in rollout.obs))
                pol, wdl, legacy = (buf[ix] for buf in rollout.targets)
                pol = torch.cat((pol, mirror.mirror_logits(pol))).log_softmax(-1)
                wdl = torch.cat((wdl, wdl)).log_softmax(-1)
                legacy = torch.cat((legacy, legacy))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16 and not student.qat_enabled):
                    s_pol, s_wdl, s_legacy = student.forward_rollout(*obs)
                loss = (F.kl_div(s_pol.log_softmax(-1), pol, reduction="batchmean", log_target=True)
                        + 0.5 * F.kl_div(s_wdl.log_softmax(-1), wdl, reduction="batchmean", log_target=True)
                        + 0.1 * F.mse_loss(s_legacy, legacy))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                student.project_hypersphere_()
                step += 1
            frames += banks * env.half
            if chunk == 1 or chunk % 25 == 0 or chunk == len(chunks):
                metrics = holdout_metrics(student, holdout, batch)
                metrics["jfps"] = frames / (time.perf_counter() - start)
                phase = "QAT" if student.qat_enabled else "float"
                print(f"[FastRoll {phase} {step}/{total_steps}, frames={frames}] {json.dumps(metrics)}", flush=True)
    finally:
        env.close()

    params = student.export_v4net4_bin(args.out_v4net4)
    if params != 578_806 or args.out_v4net4.stat().st_size != 2_315_296:
        raise AssertionError("Unexpected V4-FastRoll export size")
    result = {"before": before, "after": metrics, "joint_frames": frames,
              "float_steps": fp_steps, "qat_steps": qat_steps, "exported_params": params}
    save_checkpoint(args.out_pt, {"model": student.cpu().state_dict(), "model_config": student.config(),
                                  "qat_enabled": student.qat_enabled, "metrics": result})
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out-pt", type=Path, required=True)
    p.add_argument("--out-v4net4", type=Path, required=True)
    p.add_argument("--total-frames", type=int, default=80_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--num-threads", type=int, default=60)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--batch-size", type=int, default=8192, help="Total seats after 2x mirror augmentation")
    p.add_argument("--dll", type=Path, help="Path to tt_vec_env_v4.dll or libtt_vec_env_v4.so")
    add_runtime_args(p)
    print(json.dumps(train(p.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
