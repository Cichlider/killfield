"""Gen 4 (`V4-Hydra-SimBa`, Schema V4) production trainer: Kickstarting + PPO + PPG + 2x mirror augmentation.

Pipeline (GEN4_ULTIMATE_BLUEPRINT §3.4, §4):
- Double-buffered split-bank rollout: Bank A GPU forward overlaps Bank B C++ ``step_bank_async`` (and vice versa).
- Frozen symmetric ObsNorm calibration at fresh start (stored in ``.pt`` and ``.v4net4``).
- Online Kickstarting from frozen ``V3.5 3x512`` (``V4V3Net``):
    K0 (0 -> k0):   Jump-Start DAgger, teacher drives Main seats with prob 1 -> 0; loss = KL_pol + KL_wdl + 0.3 aux.
    K1 (k0 -> end): PPO + PPG; lambda_kick_pol 0.35 -> 0 (cosine, by kick_end), lambda_kick_val 0.25 -> 0 (by kick_val_end);
                    EMAgnet switched on at ema_on_jf.
    K2 (> end):     v3_compat buffers disabled; teacher only for eval (and optional sparring slice).
- Exact 2x symmetry-paired GPU mirror augmentation (mirrored samples get their own exact logp_old) +
  0.015 * KL(sg pi(s) || M^-1 pi(M(s))) mirror consistency.
- PPG aux phase every ``--ppg-every`` updates (FP16 obs ring buffer on CPU / pinned / ``/dev/shm``):
    Step 1 (6 ep): value tower + val_wdl + aux heads, stem & policy frozen.
    Step 2 (2 ep): full model, 0.5 L_wdl + 0.3 L_aux + 1.5 KL(pi_old || pi).
- Calm-gated discrete CAPS on the 9-way movement marginal.
- 5-tier league: Main / PFSP (FP16 pool) / Main Exploiter / Aggressive Exploiter (draw=-0.30 on its seat) /
  Diversity floor (scripted bot_kind=2 + tau past-EMA).
- Optional QAT, ``torch.compile``, checkpoint soup, disk hygiene, exact ``remaining_jf`` resume.
Zero external / held-out bot contact: opponents are only our own nets and the built-in scripted bot.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

if sys.platform == "win32":
    from ctypes import wintypes

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mirror_v4 import MirrorV4, PERM_ACT, SIGN_OPP_DELTA, data_driven_norm_mask, symmetrize_obs_stats  # noqa: E402
from models_v4 import (  # noqa: E402
    AUX_DEATH_DIM,
    DEATH_HORIZONS,
    G4_BULLET_DIM,
    G4_MAX_BULLETS,
    G4_NUM_ACTIONS,
    G4_SELF_DIM,
    G4HydraSimBaNet,
)

V3_SELF_DIM = 200
V3_BULLET_DIM = 20

# Schema V4 self-feature indices used by the trainer
IDX_OWN_ALIVE = 8
IDX_OPP_ALIVE = 27
IDX_DIST = 16  # dist / (6 * scale)
IDX_CLOSEST_OWN_T = 131  # closest[seat].time_feature() (t / 60)
IDX_OWN_AIM_HIT = 135
IDX_OPP_AIM_HIT = 141

OWNER_MAIN, OWNER_EM, OWNER_EA, OWNER_PFSP, OWNER_SCR, OWNER_DIV, OWNER_TEACH = range(7)


# =============================================================================================
# Utilities
# =============================================================================================
def rss_mb() -> float:
    if sys.platform == "win32":
        try:
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as f:
                rss_pages = int(f.read().split()[1])
            return rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
        except Exception:
            pass
    return -1.0


def model_config_from_args(args) -> dict:
    return {
        "hidden_dim": int(args.hidden_dim),
        "stem_blocks": int(args.stem_blocks),
        "policy_blocks": int(args.policy_blocks),
        "value_blocks": int(args.value_blocks),
        "act_kind": int(args.act_kind),
    }


def build_model(cfg: dict, device) -> G4HydraSimBaNet:
    return G4HydraSimBaNet(**cfg).to(device)


def half_state_dict(sd: dict) -> dict:
    """FP16 snapshot (keeps obs-norm buffers in FP32 so mirror equivariance stays exact)."""
    out = {}
    for k, v in sd.items():
        v = v.detach().cpu()
        if v.is_floating_point() and not k.startswith("obs_"):
            out[k] = v.to(torch.float16).clone()
        else:
            out[k] = v.clone()
    return out


@torch.no_grad()
def load_half_state(model: nn.Module, sd: dict) -> None:
    own = model.state_dict()
    for k, v in sd.items():
        if k in own:
            own[k].copy_(v.to(own[k].dtype))


def load_teacher_v3(path: str, device) -> nn.Module:
    from models_v3 import V4V3Net  # local import (models_v3 only needs env_bridge_v3 constants)

    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "ema_model" in ck:
        sd = ck["ema_model"]
    elif isinstance(ck, dict) and "model" in ck:
        sd = ck["model"]
    else:
        sd = ck
    hidden = int(sd["in_fc.weight"].shape[0])
    teacher = V4V3Net(hidden_dim=hidden).to(device)
    teacher.load_state_dict(sd)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def kick_schedule(jf: int, args, has_teacher: bool) -> dict:
    """Stage & coefficients at absolute joint frame ``jf``."""
    ema_on = jf >= int(args.ema_on_jf) if has_teacher else jf >= int(args.ema_start_jf)
    if not has_teacher:
        return {"stage": "RL", "teacher_prob": 0.0, "lam_pol": 0.0, "lam_val": 0.0, "distill_only": False, "ema_on": ema_on}
    k0 = int(args.kickstart_k0_jf)
    k_end = int(args.kickstart_end_jf)
    k_val_end = min(int(args.kickstart_val_end_jf), k_end)
    if jf < k0:
        return {"stage": "K0", "teacher_prob": max(0.0, 1.0 - jf / max(1, k0)), "lam_pol": 1.0, "lam_val": 1.0,
                "distill_only": True, "ema_on": False}
    if jf < k_end:
        fp = min(1.0, (jf - k0) / max(1, k_end - k0))
        fv = min(1.0, (jf - k0) / max(1, k_val_end - k0)) if k_val_end > k0 else 1.0
        lam_pol = args.kick_pol_coef * 0.5 * (1.0 + math.cos(math.pi * fp))
        lam_val = args.kick_val_coef * 0.5 * (1.0 + math.cos(math.pi * fv)) if jf < k_val_end else 0.0
        return {"stage": "K1", "teacher_prob": 0.0, "lam_pol": lam_pol, "lam_val": lam_val, "distill_only": False, "ema_on": ema_on}
    return {"stage": "K2", "teacher_prob": 0.0, "lam_pol": 0.0, "lam_val": 0.0, "distill_only": False, "ema_on": ema_on}


# =============================================================================================
# Labels: GAE W/D/L, death / opp-action / opp-pose-delta / MC outcome
# =============================================================================================
def compute_wdl_gae(wdl_p: np.ndarray, last_wdl_p: np.ndarray, rew: np.ndarray, done: np.ndarray,
                    eff_rew: np.ndarray, seat_c: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact gamma=1 distributional TD(lambda) W/D/L targets + scalar GAE on U = P(W) - P(L) - c P(D).

    wdl_p [T,N,2,3], last_wdl_p [N,2,3], rew/eff_rew [T,N,2], done [T,N], seat_c [N,2].
    """
    T = wdl_p.shape[0]
    wdl_tgt = np.empty_like(wdl_p, dtype=np.float32)
    adv = np.empty(rew.shape, dtype=np.float32)
    next_g = last_wdl_p.astype(np.float32).copy()
    next_u = last_wdl_p[..., 0] - last_wdl_p[..., 2] - seat_c * last_wdl_p[..., 1]
    gae = np.zeros(rew.shape[1:], dtype=np.float32)
    for t in reversed(range(T)):
        d = done[t] != 0
        not_done = (~d).astype(np.float32)[:, None]
        r = rew[t]
        term = np.zeros(wdl_p.shape[1:], dtype=np.float32)
        term[..., 0] = (r > 0.5)
        term[..., 2] = (r < -0.5)
        term[..., 1] = 1.0 - term[..., 0] - term[..., 2]
        next_p = last_wdl_p if t == T - 1 else wdl_p[t + 1]
        cont = (1.0 - lam) * next_p + lam * next_g
        cur_g = np.where(d[:, None, None], term, cont)
        wdl_tgt[t] = cur_g
        next_g = cur_g
        cur_u = wdl_p[t, ..., 0] - wdl_p[t, ..., 2] - seat_c * wdl_p[t, ..., 1]
        delta = eff_rew[t] + not_done * next_u - cur_u
        gae = delta + lam * not_done * gae
        adv[t] = gae
        next_u = cur_u
    return wdl_tgt, adv


def compute_aux_labels(acts: np.ndarray, dones: np.ndarray, died: np.ndarray, alive: np.ndarray,
                       poses: np.ndarray, rewards: np.ndarray, horizons=DEATH_HORIZONS) -> Dict[str, np.ndarray]:
    """Exact auxiliary labels over a contiguous per-env timeline of length L.

    acts [L,E,2] int, dones [L,E], died [L,E,2] (death during step t), alive [L,E,2] (own alive at obs t),
    poses [L+1,E,2,4] = {x/scale, y/scale, rot_deg, fired_this_tick} at obs times 0..L, rewards [L,E,2].
    Returns death [L,E,2,8] (own_6,12,24,48, opp_6,12,24,48) + mask, opp_act [L,E,2] + mask,
    opp_delta [L,E,2,4] (dx_ego, dy_ego, dtheta/60, fired_6t) + mask, mc_wdl [L,E,2,3] + mc_valid [L,E,2].
    """
    L, E = dones.shape
    BIG = 1 << 40
    dones_b = dones.astype(bool)
    died_b = died.astype(bool)
    alive_b = alive.astype(bool)
    dist_done = np.empty((L, E), dtype=np.int64)
    dd = np.empty((L, E, 2), dtype=np.int64)
    out_rew = np.zeros((L, E, 2), dtype=np.float32)
    n_done = np.full(E, BIG, dtype=np.int64)
    n_dd = np.full((E, 2), BIG, dtype=np.int64)
    n_rew = np.zeros((E, 2), dtype=np.float32)
    for t in reversed(range(L)):
        d = dones_b[t]
        n_done = np.where(d, 0, n_done + 1)
        n_rew = np.where(d[:, None], rewards[t], n_rew)
        base = np.where(d[:, None], BIG, n_dd + 1)
        n_dd = np.where(died_b[t], 0, base)
        dist_done[t] = n_done
        dd[t] = n_dd
        out_rew[t] = n_rew
    t_idx = np.arange(L)[:, None]
    death = np.zeros((L, E, 2, AUX_DEATH_DIM), dtype=np.float32)
    death_m = np.zeros((L, E, 2, AUX_DEATH_DIM), dtype=np.float32)
    nh = len(horizons)
    for s in (0, 1):
        o = 1 - s
        for hi, H in enumerate(horizons):
            full = (t_idx + H) <= L
            ended = dist_done < H
            for c_off, tgt_seat in ((0, s), (nh, o)):
                lab = dd[:, :, tgt_seat] < H
                val = alive_b[:, :, tgt_seat] & (lab | ended | full)
                death[:, :, s, c_off + hi] = lab
                death_m[:, :, s, c_off + hi] = val
    opp_act = acts[:, :, ::-1].astype(np.int64).copy()
    opp_act_m = alive_b[:, :, ::-1].astype(np.float32).copy()

    opp_delta = np.zeros((L, E, 2, 4), dtype=np.float32)
    opp_delta_m = np.zeros((L, E, 2), dtype=np.float32)
    K = 6
    if L >= K:
        n = L - K + 1  # t in [0, L-K]  (poses has L+1 entries)
        p0 = poses[:n]
        p6 = poses[K : K + n]
        fired = np.max(np.stack([poses[k : k + n, :, :, 3] for k in range(1, K + 1)], axis=0), axis=0)  # [n,E,2]
        for s in (0, 1):
            o = 1 - s
            rot = np.deg2rad(p0[:, :, s, 2].astype(np.float64))
            fx, fy = np.sin(rot), -np.cos(rot)
            rx, ry = -fy, fx
            dx = (p6[:, :, o, 0] - p0[:, :, o, 0]).astype(np.float64)
            dy = (p6[:, :, o, 1] - p0[:, :, o, 1]).astype(np.float64)
            dth = (p6[:, :, o, 2] - p0[:, :, o, 2]).astype(np.float64)
            dth = (dth + 180.0) % 360.0 - 180.0
            opp_delta[:n, :, s, 0] = np.clip(dx * fx + dy * fy, -3.0, 3.0)
            opp_delta[:n, :, s, 1] = np.clip(dx * rx + dy * ry, -3.0, 3.0)
            opp_delta[:n, :, s, 2] = dth / 60.0
            opp_delta[:n, :, s, 3] = fired[:, :, o] > 0.5
            opp_delta_m[:n, :, s] = ((dist_done[:n] >= K) & alive_b[:n, :, o]).astype(np.float32)

    mc_valid = np.repeat((dist_done < (BIG // 2))[:, :, None], 2, axis=2)
    mc_wdl = np.zeros((L, E, 2, 3), dtype=np.float32)
    mc_wdl[..., 0] = out_rew > 0.5
    mc_wdl[..., 2] = out_rew < -0.5
    mc_wdl[..., 1] = 1.0 - mc_wdl[..., 0] - mc_wdl[..., 2]
    mc_wdl *= mc_valid[..., None]
    return {
        "death": death, "death_m": death_m,
        "opp_act": opp_act, "opp_act_m": opp_act_m,
        "opp_delta": opp_delta, "opp_delta_m": opp_delta_m,
        "mc_wdl": mc_wdl, "mc_valid": mc_valid.astype(np.float32),
    }


def calm_mask_torch(self_obs: torch.Tensor, act: torch.Tensor, prev_act: torch.Tensor,
                    prev_done: torch.Tensor, prev_valid: torch.Tensor) -> torch.Tensor:
    """Calm transitions for CAPS (all tensors broadcast to the same leading shape)."""
    s = self_obs
    calm = (s[..., IDX_OWN_ALIVE] > 0.5)
    calm &= s[..., IDX_DIST] > (2.0 / 6.0)
    calm &= s[..., IDX_CLOSEST_OWN_T] > (18.0 / 60.0)
    calm &= s[..., IDX_OWN_AIM_HIT] < 0.5
    calm &= s[..., IDX_OPP_AIM_HIT] < 0.5
    calm &= (act & 1) == 0
    calm &= (prev_act & 1) == 0
    calm &= prev_done == 0
    calm &= prev_valid
    return calm


def move9_logprobs(logits: torch.Tensor) -> torch.Tensor:
    """log pi_move over 9 movement classes (marginalize fire = 0, 1); action = move*2 + fire."""
    lp = F.log_softmax(logits.float(), dim=-1)
    return torch.logsumexp(lp.view(*lp.shape[:-1], 9, 2), dim=-1)


# =============================================================================================
# Loss helpers
# =============================================================================================
def aux_losses(a_death, a_oact, a_odelta, lab: dict) -> torch.Tensor:
    dm = lab["death_m"]
    l_death = (F.binary_cross_entropy_with_logits(a_death, lab["death"], reduction="none") * dm).sum() / dm.sum().clamp(min=1.0)
    om = lab["opp_act_m"]
    l_oact = (F.cross_entropy(a_oact, lab["opp_act"], reduction="none") * om).sum() / om.sum().clamp(min=1.0)
    xm = lab["opp_delta_m"]
    mse = (a_odelta[:, :3] - lab["opp_delta"][:, :3]).pow(2).sum(-1)
    bce = F.binary_cross_entropy_with_logits(a_odelta[:, 3], lab["opp_delta"][:, 3], reduction="none")
    l_odelta = ((mse + bce) * xm).sum() / xm.sum().clamp(min=1.0)
    return l_death + 0.5 * l_oact + 0.5 * l_odelta


def mirror_labels(mir: MirrorV4, lab: dict) -> dict:
    out = dict(lab)
    out["opp_act"] = mir.mirror_actions(lab["opp_act"])
    out["opp_delta"] = mir.mirror_opp_delta(lab["opp_delta"])
    return out


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (x * m).sum() / m.sum().clamp(min=1.0)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(enabled and device.type == "cuda"))


@torch.no_grad()
def measure_mirror_sym(model: G4HydraSimBaNet, s: torch.Tensor, b: torch.Tensor, m: torch.Tensor,
                       mir: MirrorV4, use_bf16: bool, pol_fn: Optional[Callable] = None,
                       max_n: int = 2048) -> Tuple[float, float]:
    """Diagnostic symmetric mirror KL and argmax agreement on a sample of alive states."""
    n = min(int(s.shape[0]), max_n)
    if n < 16:
        return 0.0, 1.0
    model.eval()
    fn = pol_fn if pol_fn is not None else model.forward_policy_only
    ss, bb, mm = s[:n].float(), b[:n].float(), m[:n].float()
    sm, bm = mir.mirror_obs(ss, bb)
    with _autocast(s.device, use_bf16):
        lg_o = fn(ss, bb, mm).float()
        lg_m = mir.mirror_logits(fn(sm, bm, mm).float())
    lp_o = F.log_softmax(lg_o, dim=-1)
    lp_m = F.log_softmax(lg_m, dim=-1)
    kl = 0.5 * ((lp_o.exp() * (lp_o - lp_m)).sum(-1) + (lp_m.exp() * (lp_m - lp_o)).sum(-1))
    agree = (lg_o.argmax(-1) == lg_m.argmax(-1)).float().mean()
    return float(kl.mean().item()), float(agree.item())


@torch.no_grad()
def batched_logits(model, s, b, m, bs: int, use_bf16: bool, mir: Optional[MirrorV4] = None,
                   pol_fn: Optional[Callable] = None) -> torch.Tensor:
    out = torch.empty((s.shape[0], G4_NUM_ACTIONS), dtype=torch.float32, device=s.device)
    fn = pol_fn if pol_fn is not None else model.forward_policy_only
    for st in range(0, s.shape[0], bs):
        ed = min(s.shape[0], st + bs)
        ss, bb = s[st:ed].float(), b[st:ed].float()
        if mir is not None:
            ss, bb = mir.mirror_obs(ss, bb)
        with _autocast(s.device, use_bf16):
            out[st:ed] = fn(ss, bb, m[st:ed].float()).float()
    return out


def ppo_update(model: G4HydraSimBaNet, ema: Optional[G4HydraSimBaNet], opt: torch.optim.Optimizer,
               mir: MirrorV4, data: dict, cfg: dict) -> dict:
    """PPO (+ kickstart / mirror / CAPS / EMAgnet) or K0 distillation on flattened GPU samples.

    data: s [M,272], b [M,10,28], m [M,10], act [M], logp_old [M], adv [M], wdl_tgt [M,3], alive [M],
          death/death_m [M,8], opp_act/opp_act_m [M], opp_delta [M,4]/opp_delta_m [M];
          optional t_logits [M,18], t_wdl [M,3] (teacher), prev_logits [M,18] + calm [M] (CAPS).
    """
    dev = data["s"].device
    M = data["s"].shape[0]
    zero = {"pg": 0.0, "wdl_ce": 0.0, "aux": 0.0, "ent": 0.0, "kl_old": 0.0, "kl_ema": 0.0, "clip": 0.0,
            "kick_pol": 0.0, "kick_val": 0.0, "mir_kl": 0.0, "caps": 0.0, "n_mb": 0}
    if M < cfg.get("min_samples", 64):
        return zero
    use_bf16 = cfg["use_bf16"]
    mirror = cfg["mirror"]
    distill = cfg.get("distill_only", False)
    teacher = "t_logits" in data and (cfg["lam_pol"] > 0 or cfg["lam_val"] > 0)
    caps = "calm" in data and cfg["caps_coef"] > 0 and not distill
    mbs = int(cfg["minibatch_size"])

    alive = data["alive"].float()
    adv = data["adv"].float()
    if not distill and (alive > 0.5).sum() >= 2:
        a_sel = adv[alive > 0.5]
        adv = (adv - a_sel.mean()) / (a_sel.std(unbiased=False) + 1e-8)

    model.eval()
    pol_fn = cfg.get("pol_fn", None)
    ema_pol_fn = cfg.get("ema_pol_fn", None)
    train_fn = cfg.get("train_fn", None)
    if train_fn is None:
        train_fn = model
    logp_old_m = None
    if mirror and not distill:
        lg_m = batched_logits(model, data["s"], data["b"], data["m"], 4 * mbs, use_bf16, mir, pol_fn=pol_fn)
        logp_old_m = F.log_softmax(lg_m, dim=-1).gather(1, mir.mirror_actions(data["act"]).unsqueeze(1)).squeeze(1)
        del lg_m
    ema_lp = ema_lp_m = None
    if ema is not None and cfg["ema_beta"] > 0 and not distill:
        ema.eval()
        ema_lp = F.log_softmax(batched_logits(ema, data["s"], data["b"], data["m"], 4 * mbs, use_bf16, pol_fn=ema_pol_fn), -1)
        if mirror:
            ema_lp_m = F.log_softmax(batched_logits(ema, data["s"], data["b"], data["m"], 4 * mbs, use_bf16, mir, pol_fn=ema_pol_fn), -1)
    model.train()

    tot = dict(zero)
    n_mb = 0
    params = [p for p in model.parameters() if p.requires_grad]
    t_temp = float(cfg.get("teacher_temp", 1.0))
    logit_l2_coef = float(cfg.get("logit_l2", 0.0))
    stop_early = False
    for ep in range(int(cfg["epochs"])):
        if stop_early:
            break
        perm = torch.randperm(M, device=dev)
        ep_kl, ep_cnt = 0.0, 0
        n_full = M // mbs if M >= mbs else 1
        for bi in range(n_full):
            idx = perm[bi * mbs : (bi + 1) * mbs]
            s, b, m = data["s"][idx].float(), data["b"][idx].float(), data["m"][idx].float()
            act = data["act"][idx]
            lab = {k: data[k][idx] for k in ("death", "death_m", "opp_act", "opp_act_m", "opp_delta", "opp_delta_m")}
            lab = {k: (v.float() if k != "opp_act" else v.long()) for k, v in lab.items()}
            mal = alive[idx]
            madv = adv[idx]
            wdl_t = data["wdl_tgt"][idx].float()
            lp_old = data["logp_old"][idx].float()
            t_lg = data["t_logits"][idx].float() if teacher else None
            t_wdl = data["t_wdl"][idx].float() if teacher else None
            prev_lg = data["prev_logits"][idx].float() if caps else None
            calm = data["calm"][idx].float() if caps else None
            B0 = s.shape[0]
            if mirror:
                s_m, b_m = mir.mirror_obs(s, b)
                s = torch.cat([s, s_m], 0)
                b = torch.cat([b, b_m], 0)
                m = torch.cat([m, m], 0)
                act = torch.cat([act, mir.mirror_actions(act)], 0)
                lab_m = mirror_labels(mir, lab)
                lab = {k: torch.cat([lab[k], lab_m[k]], 0) for k in lab}
                mal = torch.cat([mal, mal], 0)
                madv = torch.cat([madv, madv], 0)
                wdl_t = torch.cat([wdl_t, wdl_t], 0)
                if not distill:
                    lp_old = torch.cat([lp_old, logp_old_m[idx]], 0)
                if teacher:
                    t_lg = torch.cat([t_lg, mir.mirror_logits(t_lg)], 0)
                    t_wdl = torch.cat([t_wdl, t_wdl], 0)
                if caps:
                    prev_lg = torch.cat([prev_lg, mir.mirror_logits(prev_lg)], 0)
                    calm = torch.cat([calm, calm], 0)

            with _autocast(dev, use_bf16):
                logits, wdl_lg, leg, a_d, a_o, a_x = train_fn(s, b, m)
            logits = logits.float()
            logp = F.log_softmax(logits, dim=-1)
            p = logp.exp()
            wdl_lp = F.log_softmax(wdl_lg.float(), dim=-1)
            wdl_ce = -(wdl_t * wdl_lp).sum(-1).mean()
            u_t = wdl_t[:, 0] - wdl_t[:, 2]
            leg_mse = 0.5 * F.mse_loss(leg.float(), u_t)
            l_aux = aux_losses(a_d.float(), a_o.float(), a_x.float(), lab)

            kick_pol = kick_val = torch.zeros((), device=dev)
            if teacher:
                t_lp = F.log_softmax(t_lg / max(t_temp, 1e-3), dim=-1)
                kick_pol = _masked_mean((t_lp.exp() * (t_lp - logp)).sum(-1), mal)
                t_wlp = torch.log(t_wdl.clamp(min=1e-8))
                kick_val = (t_wdl * (t_wlp - wdl_lp)).sum(-1).mean()

            mir_kl = torch.zeros((), device=dev)
            if mirror:
                lp_o = logp[:B0]
                lp_m_back = F.log_softmax(mir.mirror_logits(logits[B0:]), dim=-1)
                kl_om = (lp_o.detach().exp() * (lp_o.detach() - lp_m_back)).sum(-1)
                kl_mo = (lp_m_back.detach().exp() * (lp_m_back.detach() - lp_o)).sum(-1)
                mir_kl = _masked_mean(0.5 * (kl_om + kl_mo), mal[:B0])

            logit_l2 = torch.zeros((), device=dev)
            if logit_l2_coef > 0.0:
                lc = logits - logits.mean(dim=-1, keepdim=True)
                logit_l2 = _masked_mean(lc.pow(2).mean(dim=-1), mal)

            if distill:
                loss = cfg["lam_pol"] * kick_pol + cfg["lam_val"] * kick_val + cfg["k0_aux_coef"] * l_aux \
                    + cfg["mirror_coef"] * mir_kl + logit_l2_coef * logit_l2 + 0.1 * leg_mse
                pg = ent = kl_old = kl_ema = clip_frac = caps_l = torch.zeros((), device=dev)
            else:
                new_lp = logp.gather(1, act.long().unsqueeze(1)).squeeze(1)
                log_ratio = (new_lp - lp_old).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                s1 = ratio * madv
                s2 = ratio.clamp(1.0 - cfg["clip_eps"], 1.0 + cfg["clip_eps"]) * madv
                pg = -_masked_mean(torch.minimum(s1, s2), mal)
                ent = _masked_mean(-(p * logp).sum(-1), mal)
                kl_old = _masked_mean((ratio - 1.0) - log_ratio, mal)
                clip_frac = _masked_mean(((ratio - 1.0).abs() > cfg["clip_eps"]).float(), mal)
                kl_ema = torch.zeros((), device=dev)
                if ema_lp is not None:
                    e_lp = ema_lp[idx]
                    if mirror:
                        e_lp = torch.cat([e_lp, ema_lp_m[idx]], 0)
                    kl_ema = _masked_mean((p * (logp - e_lp)).sum(-1), mal)
                caps_l = torch.zeros((), device=dev)
                if caps:
                    tgt = move9_logprobs(prev_lg)
                    cur = move9_logprobs(logits)
                    caps_l = _masked_mean((tgt.exp() * (tgt - cur)).sum(-1), calm)
                loss = (pg - cfg["ent_coef"] * ent + cfg["ema_beta"] * kl_ema + cfg["vf_coef"] * wdl_ce
                        + 0.1 * leg_mse + cfg["aux_coef"] * l_aux + cfg["lam_pol"] * kick_pol
                        + cfg["lam_val"] * kick_val + cfg["mirror_coef"] * mir_kl
                        + logit_l2_coef * logit_l2 + cfg["caps_coef"] * caps_l)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            opt.step()
            model.project_hypersphere_()

            for k, v in (("pg", pg), ("wdl_ce", wdl_ce), ("aux", l_aux), ("ent", ent), ("kl_old", kl_old),
                         ("kl_ema", kl_ema), ("clip", clip_frac), ("kick_pol", kick_pol), ("kick_val", kick_val),
                         ("mir_kl", mir_kl), ("caps", caps_l)):
                tot[k] += float(v.detach().item())
            n_mb += 1
            mb_kl = float(kl_old.detach().item())
            ep_kl += mb_kl
            ep_cnt += 1
            if not distill and ((ep_cnt >= 4 and ep_kl / ep_cnt > 1.5 * cfg["target_kl"]) or mb_kl > 3.0 * cfg["target_kl"]):
                stop_early = True
                break
        if not distill and ep_cnt > 0 and ep_kl / ep_cnt > cfg["target_kl"]:
            break
    for k in tot:
        if k != "n_mb":
            tot[k] /= max(1, n_mb)
    tot["n_mb"] = n_mb
    return tot


# =============================================================================================
# PPG auxiliary ring buffer & phase
# =============================================================================================
class PPGBuffer:
    """FP16 obs ring buffer over ``capacity`` consecutive updates for a fixed env subset (exact timelines)."""

    def __init__(self, capacity: int, T: int, env_idx: np.ndarray, owner: np.ndarray, storage: str = "cpu",
                 shm_dir: str = "/dev/shm", tag: str = "g4") -> None:
        self.capacity = int(capacity)
        self.T = int(T)
        self.env_idx = np.asarray(env_idx, dtype=np.int64)
        self.E = int(self.env_idx.size)
        self.owner = owner[self.env_idx].copy()  # [E,2]
        L = self.capacity * self.T
        self.L = L
        self.storage = storage
        self._memmaps: List[Path] = []
        E = self.E
        self.s = self._alloc("s", (L, E, 2, G4_SELF_DIM), np.float16, shm_dir, tag)
        self.b = self._alloc("b", (L, E, 2, G4_MAX_BULLETS, G4_BULLET_DIM), np.float16, shm_dir, tag)
        self.m = np.zeros((L, E, 2, G4_MAX_BULLETS), dtype=np.uint8)
        self.act = np.zeros((L, E, 2), dtype=np.int16)
        self.alive = np.zeros((L, E, 2), dtype=np.uint8)
        self.done = np.zeros((L, E), dtype=np.uint8)
        self.died = np.zeros((L, E, 2), dtype=np.uint8)
        self.rew = np.zeros((L, E, 2), dtype=np.float32)
        self.poses = np.zeros((L + 1, E, 2, 4), dtype=np.float32)
        self.lam_wdl = np.zeros((L, E, 2, 3), dtype=np.float16)
        self.flip = np.zeros((L, E), dtype=np.uint8)
        self.n = 0

    def _alloc(self, name, shape, dtype, shm_dir, tag):
        if self.storage == "shm" and sys.platform != "win32" and Path(shm_dir).is_dir():
            p = Path(shm_dir) / f"tt_{tag}_ppg_{name}_{os.getpid()}.bin"
            self._memmaps.append(p)
            return np.memmap(p, dtype=dtype, mode="w+", shape=shape)
        if self.storage == "pinned" and torch.cuda.is_available():
            t = torch.zeros(shape, dtype=torch.float16, pin_memory=True)
            setattr(self, f"_pin_{name}", t)
            return t.numpy()
        return np.zeros(shape, dtype=dtype)

    def nbytes(self) -> int:
        return sum(int(np.asarray(a).nbytes) for a in (self.s, self.b, self.m, self.act, self.alive, self.done,
                                                       self.died, self.rew, self.poses, self.lam_wdl, self.flip))

    def full(self) -> bool:
        return self.n >= self.capacity

    def clear(self) -> None:
        self.n = 0

    def add(self, s_g: torch.Tensor, b_g: torch.Tensor, m_g: torch.Tensor, act: np.ndarray, alive: np.ndarray,
            done: np.ndarray, died: np.ndarray, rew: np.ndarray, poses: np.ndarray, tail_poses: np.ndarray,
            lam_wdl: np.ndarray, flip: Optional[np.ndarray] = None) -> None:
        """Append one update chunk; inputs are full [T,N,...] rollout arrays (GPU obs tensors, CPU labels)."""
        assert self.n < self.capacity
        e_t = torch.as_tensor(self.env_idx, device=s_g.device)
        sl = slice(self.n * self.T, (self.n + 1) * self.T)
        self.s[sl] = s_g.index_select(1, e_t).to(torch.float16).cpu().numpy()
        self.b[sl] = b_g.index_select(1, e_t).to(torch.float16).cpu().numpy()
        self.m[sl] = (m_g.index_select(1, e_t) > 0.5).to(torch.uint8).cpu().numpy()
        ei = self.env_idx
        self.act[sl] = act[:, ei]
        self.alive[sl] = alive[:, ei]
        self.done[sl] = done[:, ei]
        self.died[sl] = died[:, ei]
        self.rew[sl] = rew[:, ei]
        self.poses[sl] = poses[:, ei]
        self.poses[(self.n + 1) * self.T] = tail_poses[ei]
        self.lam_wdl[sl] = lam_wdl[:, ei].astype(np.float16)
        self.flip[sl] = flip[:, ei] if flip is not None else 0
        self.n += 1

    def close(self) -> None:
        for p in self._memmaps:
            try:
                p.unlink()
            except OSError:
                pass
        self._memmaps = []


def ppg_aux_phase(model: G4HydraSimBaNet, aux_opt: torch.optim.Optimizer, mir: MirrorV4, buf: PPGBuffer,
                  cfg: dict, device: torch.device) -> dict:
    t0 = time.perf_counter()
    L = buf.n * buf.T
    labels = compute_aux_labels(buf.act[:L], buf.done[:L], buf.died[:L], buf.alive[:L], buf.poses[: L + 1], buf.rew[:L])
    if hasattr(buf, "flip") and buf.flip[:L].any():
        fm = buf.flip[:L] != 0
        labels["opp_delta"][fm] = labels["opp_delta"][fm] * SIGN_OPP_DELTA
    lam = buf.lam_wdl[:L].astype(np.float32)
    w_mc = float(cfg["mc_weight"])
    mc_ok = labels["mc_valid"][..., None] > 0.5
    tgt = np.where(mc_ok, w_mc * labels["mc_wdl"] + (1.0 - w_mc) * lam, lam).astype(np.float32)

    owner_b = np.broadcast_to(buf.owner[None], (L, buf.E, 2))
    sel = np.flatnonzero(((owner_b == OWNER_MAIN) & (buf.alive[:L] > 0)).reshape(-1))
    stats = {"ppg_n": int(sel.size), "ppg_wdl1": 0.0, "ppg_aux1": 0.0, "ppg_wdl2": 0.0, "ppg_aux2": 0.0,
             "ppg_clone_kl": 0.0, "ppg_mc_frac": float(mc_ok.mean()) if mc_ok.size else 0.0}
    if sel.size < cfg.get("min_samples", 256):
        return stats
    mbs = int(cfg["minibatch_size"])
    use_bf16 = cfg["use_bf16"]
    flat = lambda a, tail: a.reshape((L * buf.E * 2,) + tail)
    S = flat(buf.s[:L], (G4_SELF_DIM,))
    Bo = flat(buf.b[:L], (G4_MAX_BULLETS, G4_BULLET_DIM))
    Mk = flat(buf.m[:L], (G4_MAX_BULLETS,))
    tgt_f = flat(tgt, (3,))
    lab_f = {
        "death": flat(labels["death"], (AUX_DEATH_DIM,)), "death_m": flat(labels["death_m"], (AUX_DEATH_DIM,)),
        "opp_act": flat(labels["opp_act"], ()), "opp_act_m": flat(labels["opp_act_m"], ()),
        "opp_delta": flat(labels["opp_delta"], (4,)), "opp_delta_m": flat(labels["opp_delta_m"], ()),
    }

    def fetch(ix: np.ndarray):
        s = torch.from_numpy(np.ascontiguousarray(S[ix])).to(device).float()
        b = torch.from_numpy(np.ascontiguousarray(Bo[ix])).to(device).float()
        m = torch.from_numpy(np.ascontiguousarray(Mk[ix])).to(device).float()
        w = torch.from_numpy(tgt_f[ix]).to(device)
        lab = {k: torch.from_numpy(np.ascontiguousarray(v[ix])).to(device) for k, v in lab_f.items()}
        lab = {k: (v.long() if k == "opp_act" else v.float()) for k, v in lab.items()}
        return s, b, m, w, lab

    # pi_old (orig + mirror) at phase start
    pol_fn = cfg.get("pol_fn", None)
    if pol_fn is None:
        pol_fn = model.forward_policy_only
    train_fn = cfg.get("train_fn", None)
    if train_fn is None:
        train_fn = model
    stem_fn = cfg.get("stem_fn", None)
    if stem_fn is None:
        stem_fn = model.encode_stem
    val_step_fn = cfg.get("val_step_fn", None)
    model.eval()
    old_lp = torch.empty((sel.size, G4_NUM_ACTIONS), dtype=torch.float16, device=device)
    old_lp_m = torch.empty_like(old_lp)
    with torch.no_grad():
        for st in range(0, sel.size, 4 * mbs):
            ix = sel[st : st + 4 * mbs]
            s, b, m, _, _ = fetch(ix)
            with _autocast(device, use_bf16):
                old_lp[st : st + ix.size] = F.log_softmax(pol_fn(s, b, m).float(), -1).half()
                s2, b2 = mir.mirror_obs(s, b)
                old_lp_m[st : st + ix.size] = F.log_softmax(pol_fn(s2, b2, m).float(), -1).half()

    value_prefixes = ("value_tower.", "val_wdl", "val_legacy", "aux_")
    saved_rg = {n: p.requires_grad for n, p in model.named_parameters()}

    def run_step(epochs: int, full: bool) -> Tuple[float, float, float]:
        for n, p in model.named_parameters():
            p.requires_grad_(True if full else n.startswith(value_prefixes))
        params = [p for p in model.parameters() if p.requires_grad]
        model.train()
        sw = sa = sk = 0.0
        cnt = 0
        for _ in range(epochs):
            order = np.random.permutation(sel.size)
            nb = max(1, sel.size // mbs)
            for bi in range(nb):
                loc = order[bi * mbs : (bi + 1) * mbs]
                ix = sel[loc]
                s, b, m, w, lab = fetch(ix)
                s_m, b_m = mir.mirror_obs(s, b)
                lab_m = mirror_labels(mir, lab)
                s_c, b_c, m_c = torch.cat([s, s_m]), torch.cat([b, b_m]), torch.cat([m, m])
                w_c = torch.cat([w, w])
                lab_c = {k: torch.cat([lab[k], lab_m[k]]) for k in lab}
                with _autocast(device, use_bf16):
                    if full:
                        logits, wdl_lg, leg, a_d, a_o, a_x = train_fn(s_c, b_c, m_c)
                    else:
                        with torch.no_grad():
                            h = stem_fn(s_c, b_c, m_c)
                        if val_step_fn is not None:
                            wdl_lg, leg, a_d, a_o, a_x = val_step_fn(h.detach())
                        else:
                            h_val = model.value_trunk(h.detach())
                            wdl_lg, leg = model.heads_value(h_val)
                            a_d, a_o, a_x = model.heads_aux(h_val)
                wdl_ce = -(w_c * F.log_softmax(wdl_lg.float(), -1)).sum(-1).mean()
                leg_mse = 0.5 * F.mse_loss(leg.float(), w_c[:, 0] - w_c[:, 2])
                l_aux = aux_losses(a_d.float(), a_o.float(), a_x.float(), lab_c)
                if full:
                    lp = F.log_softmax(logits.float(), -1)
                    lt = loc_t(loc)
                    if cfg.get("sym_clone", True):
                        p0 = old_lp[lt].float().exp()
                        pm = old_lp_m[lt].float().exp()
                        p_sym = (0.5 * (p0 + mir.mirror_logits(pm))).clamp(min=1e-8)
                        tp = torch.cat([p_sym, mir.mirror_logits(p_sym)], 0)
                        kl = (tp * (tp.log() - lp)).sum(-1).mean()
                    else:
                        olp = torch.cat([old_lp[lt], old_lp_m[lt]]).float()
                        kl = (olp.exp() * (olp - lp)).sum(-1).mean()
                    loss = cfg["wdl_coef2"] * wdl_ce + cfg["aux_coef2"] * l_aux + cfg["beta_clone"] * kl + 0.05 * leg_mse
                else:
                    kl = torch.zeros((), device=device)
                    loss = wdl_ce + cfg["aux_coef1"] * l_aux + 0.1 * leg_mse
                if not torch.isfinite(loss):
                    continue
                aux_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                aux_opt.step()
                model.project_hypersphere_()
                sw += float(wdl_ce.item())
                sa += float(l_aux.item())
                sk += float(kl.item())
                cnt += 1
        c = max(1, cnt)
        return sw / c, sa / c, sk / c

    def loc_t(loc: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(loc).to(device)

    try:
        stats["ppg_wdl1"], stats["ppg_aux1"], _ = run_step(int(cfg["epochs1"]), full=False)
        stats["ppg_wdl2"], stats["ppg_aux2"], stats["ppg_clone_kl"] = run_step(int(cfg["epochs2"]), full=True)
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(saved_rg.get(n, True))
    stats["ppg_s"] = round(time.perf_counter() - t0, 2)
    return stats


# =============================================================================================
# League pool
# =============================================================================================
class PFSPPool:
    def __init__(self, max_size: int = 64) -> None:
        self.max_size = int(max_size)
        self.items: List[dict] = []

    def add(self, upd: int, jf: int, sd: dict, tag: str, pinned: bool = False) -> None:
        entry = {"upd": upd, "jf": jf, "tag": tag, "pinned": pinned, "sd": half_state_dict(sd), "w": 1.0, "n": 2.0}
        if len(self.items) >= self.max_size:
            ev = [i for i, it in enumerate(self.items) if not it.get("pinned", False)]
            if ev:
                half = ev[: max(1, len(ev) // 2)]
                self.items.pop(max(half, key=lambda i: self.items[i]["w"] / max(self.items[i]["n"], 1.0)))
        self.items.append(entry)

    def sample(self, rng: np.random.Generator, tags: Optional[Tuple[str, ...]] = None) -> Tuple[int, Optional[dict]]:
        cand = [i for i, it in enumerate(self.items) if tags is None or it["tag"] in tags]
        if not cand:
            return -1, None
        pr = np.array([(1.0 - self.items[i]["w"] / max(self.items[i]["n"], 1.0)) ** 2 + 0.12 for i in cand])
        pr /= pr.sum()
        j = cand[int(rng.choice(len(cand), p=pr))]
        return j, self.items[j]

    def update_score(self, idx: int, wins: float, games: float) -> None:
        if 0 <= idx < len(self.items) and games > 0:
            it = self.items[idx]
            it["w"] = 0.85 * it["w"] + wins
            it["n"] = 0.85 * it["n"] + games

    def __len__(self) -> int:
        return len(self.items)


def league_layout(bank_n: int, args) -> Dict[str, int]:
    """Per-bank tier counts (identical layout in both banks => static shapes)."""
    def cnt(frac: float) -> int:
        return max(0, int(round(bank_n * frac)))
    lay = {
        "pfsp": cnt(args.pfsp_frac), "em": cnt(args.main_expl_frac), "ea": cnt(args.agg_expl_frac),
        "scr": cnt(args.scripted_frac), "div": cnt(args.div_ema_frac), "teach": cnt(args.teacher_spar_frac),
    }
    lay["main"] = bank_n - sum(lay.values())
    assert lay["main"] >= 1, f"league layout leaves no Main envs: {lay}"
    return lay


def build_owner(N: int, half: int, lay: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    """owner [N,2] and opp_seat [N] (alternating seats so every tier is seat-balanced)."""
    owner = np.zeros((N, 2), dtype=np.int8)
    opp_seat = (np.arange(N) % 2).astype(np.int64)
    order = [("main", OWNER_MAIN), ("pfsp", OWNER_PFSP), ("em", OWNER_EM), ("ea", OWNER_EA),
             ("scr", OWNER_SCR), ("div", OWNER_DIV), ("teach", OWNER_TEACH)]
    for bank in (0, 1):
        base = bank * half
        pos = base
        for name, code in order:
            for e in range(pos, pos + lay[name]):
                if code != OWNER_MAIN:
                    owner[e, opp_seat[e]] = code
            pos += lay[name]
    return owner, opp_seat


# =============================================================================================
# Evaluation (separate small env, natural 750 starts, argmax play)
# =============================================================================================
@torch.no_grad()
def eval_match(cand: G4HydraSimBaNet, opp_kind: str, opp_model: Optional[nn.Module], env_factory: Callable,
               device: torch.device, num_games: int = 200, num_threads: int = 8, base_seed: int = 880001,
               active_cap: int = 750, use_bf16: bool = False) -> dict:
    t0 = time.perf_counter()
    cand.eval()
    G = max(2, int(num_games) + (int(num_games) % 2))
    compat = opp_kind == "teacher"
    env = env_factory(G, num_threads, active_cap, base_seed, compat, False)
    try:
        env.set_curriculum(0.0, 0.0, 1.0 if active_cap == 750 else 0.0, 0.0)
        env.reset(base_seed)
        c_seat = np.arange(G) % 2
        o_seat = 1 - c_seat
        ar = np.arange(G)
        finished = np.zeros(G, bool)
        outcome = np.zeros(G, np.float32)
        trunc = np.zeros(G, bool)
        frames = np.zeros(G, np.int64)
        prev_mv = np.full(G, -1, np.int64)
        flips = moves = 0
        max_steps = 4000
        for _ in range(max_steps):
            if finished.all():
                break
            s = torch.from_numpy(env.self_obs[ar, c_seat]).to(device)
            b = torch.from_numpy(env.bul_obs[ar, c_seat]).to(device)
            m = torch.from_numpy(env.bul_mask[ar, c_seat]).to(device)
            with _autocast(device, use_bf16):
                ca = cand.forward_policy_only(s, b, m).float().argmax(-1).cpu().numpy()
            alive_c = env.self_obs[ar, c_seat, IDX_OWN_ALIVE] > 0.5
            mv = ca // 2
            live = (~finished) & alive_c & (prev_mv >= 0)
            flips += int((live & (mv != prev_mv)).sum())
            moves += int(live.sum())
            prev_mv = np.where(alive_c & ~finished, mv, -1)
            acts = np.zeros((G, 2), dtype=np.int32)
            acts[ar, c_seat] = ca
            if opp_kind == "scripted":
                a0 = env.scripted_actions_range(0, 2, 0, G)
                a1 = env.scripted_actions_range(1, 2, 0, G)
                acts[ar, o_seat] = np.where(o_seat == 0, a0, a1)
            elif opp_kind == "teacher":
                os_ = torch.from_numpy(env.v3_self[ar, o_seat]).to(device)
                ob = torch.from_numpy(env.v3_bul[ar, o_seat]).to(device)
                om = torch.from_numpy(env.v3_mask[ar, o_seat]).to(device)
                acts[ar, o_seat] = opp_model(os_, ob, om)[0].float().argmax(-1).cpu().numpy()
            else:
                os_ = torch.from_numpy(env.self_obs[ar, o_seat]).to(device)
                ob = torch.from_numpy(env.bul_obs[ar, o_seat]).to(device)
                om = torch.from_numpy(env.bul_mask[ar, o_seat]).to(device)
                with _autocast(device, use_bf16):
                    acts[ar, o_seat] = opp_model.forward_policy_only(os_, ob, om).float().argmax(-1).cpu().numpy()
            _, _, _, rews, dones, truncs, _, _, _ = env.step(acts)
            frames += (~finished)
            newly = (~finished) & (dones != 0)
            if newly.any():
                ni = np.flatnonzero(newly)
                outcome[ni] = rews[ni, c_seat[ni]]
                trunc[ni] = truncs[ni] != 0
                finished[ni] = True
                prev_mv[ni] = -1
    finally:
        env.close()
    w = int((outcome > 0.5).sum())
    l = int((outcome < -0.5).sum())
    d = G - w - l
    to = int((trunc & (np.abs(outcome) < 0.5)).sum())
    return {
        "games": G, "wins": w, "losses": l, "draws": d, "timeouts": to,
        "score_rate": round((w + 0.5 * d) / G, 4), "timeout_pct": round(100.0 * to / G, 1),
        "flip_rate": round(flips / max(1, moves), 4), "avg_frames": round(float(frames.mean()), 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================================
# ObsNorm calibration
# =============================================================================================
@torch.no_grad()
def calibrate_obs_norm(env, frames: int, device, teacher: Optional[nn.Module], seed: int, use_bf16: bool) -> Tuple[np.ndarray, np.ndarray, dict]:
    N = env.num_envs
    steps = max(1, int(math.ceil(frames / max(1, N))))
    env.reset(seed)
    s1 = np.zeros(G4_SELF_DIM, np.float64)
    s2 = np.zeros(G4_SELF_DIM, np.float64)
    vmin = np.full(G4_SELF_DIM, np.inf)
    vmax = np.full(G4_SELF_DIM, -np.inf)
    binary = np.ones(G4_SELF_DIM, bool)
    cnt = 0
    rng = np.random.default_rng(seed)
    use_teacher = teacher is not None and getattr(env, "v3_compat", False)
    for _ in range(steps):
        x = env.self_obs.reshape(-1, G4_SELF_DIM).astype(np.float64)
        alive = x[:, IDX_OWN_ALIVE] > 0.5
        xa = x[alive]
        if xa.shape[0]:
            s1 += xa.sum(0)
            s2 += (xa * xa).sum(0)
            vmin = np.minimum(vmin, xa.min(0))
            vmax = np.maximum(vmax, xa.max(0))
            binary &= np.all((xa == 0.0) | (xa == 1.0), axis=0)
            cnt += xa.shape[0]
        if use_teacher:
            vs = torch.from_numpy(env.v3_self.reshape(-1, V3_SELF_DIM)).to(device)
            vb = torch.from_numpy(env.v3_bul.reshape(-1, G4_MAX_BULLETS, V3_BULLET_DIM)).to(device)
            vm = torch.from_numpy(env.v3_mask.reshape(-1, G4_MAX_BULLETS)).to(device)
            lg = teacher(vs, vb, vm)[0].float()
            acts = torch.multinomial(F.softmax(lg, -1), 1).view(N, 2).to(torch.int32).cpu().numpy()
        else:
            try:
                acts = np.stack([env.scripted_actions_range(0, 2, 0, N), env.scripted_actions_range(1, 2, 0, N)], 1)
            except Exception:
                acts = rng.integers(0, G4_NUM_ACTIONS, size=(N, 2), dtype=np.int32)
        env.step(acts.astype(np.int32))
    mean = s1 / max(1, cnt)
    var = np.maximum(s2 / max(1, cnt) - mean * mean, 0.0)
    vmin = np.where(np.isfinite(vmin), vmin, 0.0)
    vmax = np.where(np.isfinite(vmax), vmax, 0.0)
    mask = data_driven_norm_mask(vmin, vmax, binary)
    mu, inv = symmetrize_obs_stats(mean, var, mask)
    info = {"frames": int(cnt), "normalized_channels": int(mask.sum()), "behavior": "teacher" if use_teacher else "scripted"}
    return mu, inv, info


# =============================================================================================
# Checkpoint helpers
# =============================================================================================
def make_soup(out_path: str, ckpts: List[str], key: str = "ema_model") -> None:
    sds = []
    cfg = None
    for p in ckpts:
        ck = torch.load(Path(p), map_location="cpu", weights_only=False)
        sd = ck.get(key, ck.get("model")) if isinstance(ck, dict) else ck
        sds.append(sd)
        cfg = cfg or (ck.get("model_config") if isinstance(ck, dict) else None)
    assert sds, "no checkpoints"
    soup = {}
    for k in sds[0]:
        if k.startswith("obs_"):
            for sd in sds[1:]:
                assert torch.equal(sd[k].float(), sds[0][k].float()), f"ObsNorm buffer {k} differs between soup members"
            soup[k] = sds[0][k].clone()
        else:
            soup[k] = sum(sd[k].float() for sd in sds) / len(sds)
    if cfg is None:
        H = int(soup["in_fc.weight"].shape[0])
        cnt = lambda pre: len({k.split(".")[1] for k in soup if k.startswith(pre)})
        cfg = {"hidden_dim": H, "stem_blocks": cnt("stem."), "policy_blocks": cnt("policy_tower."),
               "value_blocks": cnt("value_tower."), "act_kind": 0}
    net = G4HydraSimBaNet(**cfg)
    net.load_state_dict(soup)
    net.project_hypersphere_()
    sd = net.state_dict()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd, "ema_model": sd, "model_config": cfg, "soup_of": list(ckpts)}, out)
    net.export_v4net4_bin(out.with_suffix(".v4net4"))
    print(f"Soup of {len(sds)} checkpoints -> {out} (+ .v4net4)", flush=True)


def prune_milestones(ckpt_dir: Path, keep: int) -> List[str]:
    """Keep only the newest ``keep`` milestone tags (files ``ms_<jf>M.*`` this trainer wrote)."""
    tags = sorted({p.name.split(".")[0].replace("_ema", "") for p in ckpt_dir.glob("ms_*M*")},
                  key=lambda t: int(t.split("_")[1].rstrip("M")))
    removed = []
    for t in tags[: max(0, len(tags) - keep)]:
        for p in ckpt_dir.glob(f"{t}.*"):
            p.unlink(missing_ok=True)
            removed.append(p.name)
        for p in ckpt_dir.glob(f"{t}_ema.*"):
            p.unlink(missing_ok=True)
            removed.append(p.name)
    return removed


def default_env_factory(num_envs, num_threads, default_cap, seed, enable_v3_compat, pin_memory, dll_path=None):
    from env_bridge_v4 import VecEnvV4

    return VecEnvV4(num_envs=num_envs, num_threads=num_threads, default_cap=default_cap, master_seed=seed,
                    dll_path=dll_path, enable_v3_compat=enable_v3_compat, pin_memory=pin_memory)


# =============================================================================================
# Main training loop
# =============================================================================================
def train(args: argparse.Namespace, env_factory: Optional[Callable] = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if env_factory is None:
        env_factory = lambda *a: default_env_factory(*a, dll_path=args.dll)  # noqa: E731
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(max(1, min(int(args.torch_threads), os.cpu_count() or 1)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    N, T = int(args.num_envs), int(args.rollout_steps)
    assert N % 2 == 0
    half = N // 2
    mir = MirrorV4(device)

    # ---------------- models
    cfg_m = model_config_from_args(args)
    resume = torch.load(Path(args.resume), map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None and "model_config" in resume:
        cfg_m = dict(resume["model_config"])
    model = build_model(cfg_m, device)
    ema_model = build_model(cfg_m, device)
    expl_main = build_model(cfg_m, device)
    expl_agg = build_model(cfg_m, device)
    pfsp_opp = build_model(cfg_m, device).eval()
    div_opp = build_model(cfg_m, device).eval()
    for net in (ema_model, pfsp_opp, div_opp):
        for p in net.parameters():
            p.requires_grad_(False)
    if args.qat:
        for net in (model, ema_model, expl_main, expl_agg):
            net.qat_enabled = True

    adam_kw = {"eps": 1e-5, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        adam_kw["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, **adam_kw)
    aux_opt = torch.optim.AdamW(model.parameters(), lr=args.ppg_lr, **adam_kw)
    em_opt = torch.optim.AdamW(expl_main.parameters(), lr=args.lr * args.em_lr_mult, **adam_kw)
    ea_opt = torch.optim.AdamW(expl_agg.parameters(), lr=args.lr, **adam_kw)

    teacher = load_teacher_v3(args.kickstart_v3_pt, device) if args.kickstart_v3_pt else None
    has_teacher = teacher is not None
    pool = PFSPPool(args.max_snapshots)
    state = {"upd": 0, "jf": 0, "ema_beta": float(args.ema_beta_init), "em_wr": 0.5, "ea_wr": 0.5,
             "em_age": 0, "ea_age": 0, "em_grads": 0, "ea_grads": 0, "ema_started": False, "k0_synced": False,
             "k1_start_upd": 0}

    # ---------------- environment
    sched0 = kick_schedule(int(resume.get("joint_frames", 0)) if resume else 0, args, has_teacher)
    need_compat = has_teacher and (sched0["stage"] in ("K0", "K1") or args.teacher_spar_frac > 0)
    env = env_factory(N, args.num_threads, 750, args.seed, need_compat or (has_teacher and resume is None), device.type == "cuda")
    env.set_curriculum(args.close_snap_prob, args.close_synth_prob, args.cap750_prob, args.contempt_c)

    if resume is not None:
        model.load_state_dict(resume["model"])
        ema_model.load_state_dict(resume.get("ema_model", resume["model"]))
        if not args.reset_opt:
            for o, k in ((opt, "optimizer"), (aux_opt, "aux_optimizer"), (em_opt, "em_optimizer"), (ea_opt, "ea_optimizer")):
                if k in resume:
                    try:
                        o.load_state_dict(resume[k])
                    except Exception as exc:  # pragma: no cover
                        print(f"[resume] could not load {k}: {exc}", flush=True)
        expl_main.load_state_dict(resume.get("expl_main", resume["model"]))
        expl_agg.load_state_dict(resume.get("expl_agg", resume["model"]))
        pool.items = resume.get("pool", [])
        state.update(resume.get("trainer_state", {}))
        state["upd"] = int(resume.get("upd", 0))
        state["jf"] = int(resume.get("joint_frames", 0))
        print(f"Resumed {args.resume}: upd={state['upd']} jf={state['jf']:,} pool={len(pool)}", flush=True)
    else:
        if args.init_weights:
            ck = torch.load(Path(args.init_weights), map_location="cpu", weights_only=False)
            model.load_state_dict(ck.get("ema_model", ck.get("model", ck)) if isinstance(ck, dict) else ck)
            print(f"Initialized weights (incl. ObsNorm) from {args.init_weights}", flush=True)
        elif args.obsnorm_frames > 0:
            t_c = time.perf_counter()
            mu, inv, info = calibrate_obs_norm(env, args.obsnorm_frames, device, teacher, args.seed + 7, use_bf16)
            model.set_obs_norm(mu, inv)
            print(f"ObsNorm calibrated in {time.perf_counter() - t_c:.1f}s: {info}", flush=True)
        model.project_hypersphere_()
        ema_model.load_state_dict(model.state_dict())
        expl_main.load_state_dict(model.state_dict())
        expl_agg.load_state_dict(model.state_dict())
        pool.add(0, 0, model.state_dict(), tag="init")
    for net in (ema_model,):
        net.eval()
    start_model = build_model(cfg_m, device).eval()
    start_model.load_state_dict(model.state_dict())
    for p in start_model.parameters():
        p.requires_grad_(False)

    # ---------------- league layout
    lay = league_layout(half, args)
    owner, opp_seat = build_owner(N, half, lay)
    main_seat = 1 - opp_seat
    owner_t = torch.from_numpy(owner.astype(np.int64)).to(device)

    def bank_idx(code: int, bank: int) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        s, e = bank * half, (bank + 1) * half
        ei, si = np.nonzero(owner[s:e] == code)
        return (torch.from_numpy(ei).to(device), torch.from_numpy(si.astype(np.int64)).to(device), ei, si)

    tiers = {code: [bank_idx(code, bk) for bk in (0, 1)] for code in
             (OWNER_PFSP, OWNER_EM, OWNER_EA, OWNER_SCR, OWNER_DIV, OWNER_TEACH)}
    main_mask_np = [owner[bk * half:(bk + 1) * half] == OWNER_MAIN for bk in (0, 1)]
    main_mask_bank = [torch.from_numpy(mk).to(device) for mk in main_mask_np]

    # ---------------- rollout buffers (GPU-resident obs)
    buf_s = torch.empty((T, N, 2, G4_SELF_DIM), dtype=torch.float32, device=device)
    buf_b = torch.empty((T, N, 2, G4_MAX_BULLETS, G4_BULLET_DIM), dtype=torch.float32, device=device)
    buf_m = torch.empty((T, N, 2, G4_MAX_BULLETS), dtype=torch.float32, device=device)
    buf_logp = torch.empty((T, N, 2), dtype=torch.float32, device=device)
    buf_wdl = torch.empty((T, N, 2, 3), dtype=torch.float32, device=device)
    buf_logits = torch.empty((T, N, 2, G4_NUM_ACTIONS), dtype=torch.float16, device=device)
    buf_act_g = torch.empty((T, N, 2), dtype=torch.long, device=device)
    buf_t_logits: Optional[torch.Tensor] = None
    buf_t_wdl: Optional[torch.Tensor] = None
    buf_act = np.zeros((T, N, 2), np.int64)
    buf_rew = np.zeros((T, N, 2), np.float32)
    buf_done = np.zeros((T, N), np.uint8)
    buf_died = np.zeros((T, N, 2), np.uint8)
    buf_alive = np.zeros((T, N, 2), np.uint8)
    buf_pose = np.zeros((T, N, 2, 4), np.float32)
    buf_flip = np.zeros((T, N), np.uint8)
    carry_logits = torch.zeros((N, 2, G4_NUM_ACTIONS), dtype=torch.float16, device=device)
    carry_act = torch.zeros((N, 2), dtype=torch.long, device=device)
    carry_done = torch.ones((N,), dtype=torch.long, device=device)
    carry_valid = False

    ppg_buf: Optional[PPGBuffer] = None
    if args.ppg_every > 0:
        step = max(1, int(round(1.0 / max(1e-6, args.ppg_env_frac))))
        ppg_buf = PPGBuffer(args.ppg_every, T, np.arange(0, N, step), owner, args.ppg_storage, args.shm_dir)
        print(f"PPG buffer: {ppg_buf.E} envs x {args.ppg_every} upds x T={T} = {ppg_buf.nbytes() / 2**30:.2f} GiB ({args.ppg_storage})", flush=True)

    rollout_fwd = model.forward_rollout
    train_fwd = model
    pol_fwd = model.forward_policy_only
    ema_pol_fwd = ema_model.forward_policy_only
    stem_fwd = model.encode_stem
    def _val_step_raw(h_det):
        hv = model.value_trunk(h_det)
        wl, lv = model.heads_value(hv)
        ad, ao, ax = model.heads_aux(hv)
        return wl, lv, ad, ao, ax
    val_step_fwd = _val_step_raw
    em_train_fwd = expl_main
    ea_train_fwd = expl_agg
    opp_roll_fwd = {
        OWNER_PFSP: pfsp_opp.forward_rollout,
        OWNER_DIV: div_opp.forward_rollout,
        OWNER_EM: expl_main.forward_rollout,
        OWNER_EA: expl_agg.forward_rollout,
    }
    if args.compile and device.type == "cuda":
        try:
            c_mode = args.compile_mode
            rollout_fwd = torch.compile(model.forward_rollout, mode="default")
            train_fwd = torch.compile(model, mode="default")
            pol_fwd = torch.compile(model.forward_policy_only, mode="default")
            ema_pol_fwd = torch.compile(ema_model.forward_policy_only, mode="default")
            stem_fwd = torch.compile(model.encode_stem, mode="default")
            val_step_fwd = torch.compile(_val_step_raw, mode="default")
            em_train_fwd = torch.compile(expl_main, mode="default")
            ea_train_fwd = torch.compile(expl_agg, mode="default")
            opp_roll_fwd = {k: torch.compile(fn, mode="default") for k, fn in opp_roll_fwd.items()}
            print(f"torch.compile enabled (Triton fused train+rollout+opps+PPG+exploiters, req={c_mode})", flush=True)
        except Exception as exc:  # pragma: no cover
            print(f"torch.compile failed ({exc}); eager fallback", flush=True)

    def student_fwd(s, b, m):
        with _autocast(device, use_bf16):
            lg, wd, lv = rollout_fwd(s, b, m)
        return lg.float(), wd.float(), lv.float()

    jf_per_upd = N * T
    remaining_jf = max(0, int(args.total_joint_frames) - state["jf"])
    remaining_updates = (remaining_jf + jf_per_upd - 1) // jf_per_upd
    if args.max_updates > 0:
        remaining_updates = min(remaining_updates, int(args.max_updates))
    start_upd = state["upd"] + 1
    total_updates = state["upd"] + remaining_updates
    print(
        f"Gen4 {cfg_m} params={sum(p.numel() for p in model.parameters()):,} device={device} bf16={use_bf16} qat={args.qat} | "
        f"N={N} (2x{half}) T={T} layout/bank={lay} | jf {state['jf']:,} -> {args.total_joint_frames:,} "
        f"(upds {start_upd}..{total_updates}) | teacher={'yes' if has_teacher else 'no'} stage={sched0['stage']}",
        flush=True,
    )

    state.setdefault("last_ms_bucket", state["jf"] // max(1, int(args.milestone_every_jf)))
    obs_seed = args.seed + 1000 * (state["upd"] + 1)
    env.reset(obs_seed)
    ep_flip = (rng.random(N) < 0.5) if args.mirror_aug else np.zeros(N, dtype=bool)
    pfsp_idx, div_idx = -1, -1
    t_start = time.perf_counter()
    last_stats: dict = {}
    for upd in range(start_upd, total_updates + 1):
        t_u0 = time.perf_counter()
        jf = state["jf"]
        sch = kick_schedule(jf, args, has_teacher)
        need_teacher_targets = has_teacher and (sch["lam_pol"] > 0 or sch["lam_val"] > 0 or sch["teacher_prob"] > 0)
        need_teacher_play = has_teacher and lay["teach"] > 0
        if has_teacher and getattr(env, "v3_compat", False) and not need_teacher_targets and not need_teacher_play:
            env.disable_v3_compat()
            buf_t_logits = buf_t_wdl = None
            print(f"[upd {upd}] Stage {sch['stage']}: v3_compat buffers disabled (teacher kept for eval only)", flush=True)
        if need_teacher_targets and buf_t_logits is None:
            buf_t_logits = torch.empty((T, N, 2, G4_NUM_ACTIONS), dtype=torch.float32, device=device)
            buf_t_wdl = torch.empty((T, N, 2, 3), dtype=torch.float32, device=device)

        if has_teacher and not sch["distill_only"] and not state.get("k0_synced", False) and int(args.kickstart_k0_jf) > 0:
            # Reset opts & sync exploiters/pool to the post-K0 student so K1 starts cleanly on-policy.
            expl_main.load_state_dict(model.state_dict())
            expl_agg.load_state_dict(model.state_dict())
            opt.state.clear()
            aux_opt.state.clear()
            em_opt.state.clear()
            ea_opt.state.clear()
            pool.items.clear()
            pool.add(upd, jf, model.state_dict(), tag="k0_grad", pinned=True)
            state["k0_synced"] = True
            state["k1_start_upd"] = upd
            print(f"[upd {upd}] K0->K1 handoff: reset opts & synced expl_main, expl_agg & PFSP pool at jf={jf:,}", flush=True)

        if sch["ema_on"] and not state["ema_started"]:
            ema_model.load_state_dict(model.state_dict())
            state["ema_started"] = True
            print(f"[upd {upd}] EMAgnet ON at jf={jf:,}", flush=True)

        # LR: separate supervised K0 LR; cosine + post-reset ramp in RL (K1/K2) + exploiter reset ramp
        frac = min(1.0, jf / max(1, args.total_joint_frames))
        if sch["distill_only"]:
            lr_now = float(args.k0_lr) * min(1.0, (upd - start_upd + 1) / max(1, min(4, args.lr_ramp_updates)))
        else:
            lr_now = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
            ramp_base = max(start_upd, int(state.get("k1_start_upd", 0)))
            lr_now *= min(1.0, max(1, upd - ramp_base + 1) / max(1, args.lr_ramp_updates))
        for g in opt.param_groups:
            g["lr"] = lr_now
        em_ramp = min(1.0, (state["em_age"] + 1) / 6.0)
        ea_ramp = min(1.0, (state["ea_age"] + 1) / 6.0)
        for g in em_opt.param_groups:
            g["lr"] = lr_now * args.em_lr_mult * em_ramp
        for g in ea_opt.param_groups:
            g["lr"] = lr_now * ea_ramp
        for g in aux_opt.param_groups:
            g["lr"] = args.ppg_lr * (lr_now / max(args.lr, 1e-12))
        ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac

        if len(pool) > 0 and (upd == start_upd or upd % 4 == 0):
            if lay["pfsp"] > 0:
                pfsp_idx, ent = pool.sample(rng)
                if ent is not None:
                    load_half_state(pfsp_opp, ent["sd"])
            if lay["div"] > 0:
                div_idx, ent = pool.sample(rng, ("ema_hist", "k0_grad", "init"))
                if ent is not None:
                    load_half_state(div_opp, ent["sd"])

        # ---------------- rollout (double-buffered banks; on-policy 50% per-episode mirror)
        t_c0 = time.perf_counter()
        model.eval()
        expl_main.eval()
        expl_agg.eval()
        ep = {"nat": 0, "nat_to": 0, "all": 0, "all_to": 0, "pfsp_w": 0.0, "pfsp_g": 0.0, "em_w": 0.0, "em_g": 0.0,
              "ea_w": 0.0, "ea_g": 0.0, "fire": 0, "acts": 0, "teach_ctrl": 0, "main_seats": 0}
        pending: Optional[Tuple[int, int, np.ndarray]] = None

        def finish_pending():
            nonlocal pending
            if pending is None:
                return
            bk, tt, prev_nat = pending
            env.wait()
            s, e = bk * half, (bk + 1) * half
            buf_rew[tt, s:e] = env.rewards[s:e]
            buf_done[tt, s:e] = env.dones[s:e]
            buf_died[tt, s:e] = env.died_mask[s:e]
            d = env.dones[s:e]
            if d.any():
                for li in np.flatnonzero(d):
                    gi = s + li
                    tr = bool(env.truncs[gi])
                    ep["all"] += 1
                    ep["all_to"] += int(tr)
                    if prev_nat[li]:
                        ep["nat"] += 1
                        ep["nat_to"] += int(tr)
                    code = owner[gi, opp_seat[gi]]
                    if code == OWNER_PFSP:
                        ep["pfsp_w"] += 0.5 * (float(env.rewards[gi, main_seat[gi]]) + 1.0)
                        ep["pfsp_g"] += 1.0
                    elif code == OWNER_EM:
                        ep["em_w"] += 0.5 * (float(env.rewards[gi, opp_seat[gi]]) + 1.0)
                        ep["em_g"] += 1.0
                    elif code == OWNER_EA:
                        ep["ea_w"] += 0.5 * (float(env.rewards[gi, opp_seat[gi]]) + 1.0)
                        ep["ea_g"] += 1.0
                    if args.mirror_aug:
                        ep_flip[gi] = bool(rng.random() < 0.5)
            pending = None

        with torch.no_grad():
            for t in range(T):
                for bk in (0, 1):
                    s, e = bk * half, (bk + 1) * half
                    n = e - s
                    flip_bk = ep_flip[s:e].copy()
                    buf_flip[t, s:e] = flip_bk
                    buf_s[t, s:e].copy_(torch.from_numpy(env.self_obs[s:e]), non_blocking=True)
                    buf_b[t, s:e].copy_(torch.from_numpy(env.bul_obs[s:e]), non_blocking=True)
                    buf_m[t, s:e].copy_(torch.from_numpy(env.bul_mask[s:e]), non_blocking=True)
                    fg = None
                    if flip_bk.any():
                        fg = torch.from_numpy(flip_bk).to(device)
                        s_bk = buf_s[t, s:e]
                        b_bk = buf_b[t, s:e]
                        s_bk.copy_(torch.where(fg[:, None, None], mir.mirror_self(s_bk), s_bk))
                        b_bk.copy_(torch.where(fg[:, None, None, None], mir.mirror_bul(b_bk), b_bk))
                    buf_alive[t, s:e] = env.self_obs[s:e, :, IDX_OWN_ALIVE] > 0.5
                    buf_pose[t, s:e] = env.poses[s:e]
                    st = buf_s[t, s:e].view(2 * n, G4_SELF_DIM)
                    bt = buf_b[t, s:e].view(2 * n, G4_MAX_BULLETS, G4_BULLET_DIM)
                    mt = buf_m[t, s:e].view(2 * n, G4_MAX_BULLETS)
                    lg, wd, _ = student_fwd(st, bt, mt)
                    lg = lg.view(n, 2, G4_NUM_ACTIONS)
                    wdl_p = F.softmax(wd, -1).view(n, 2, 3)

                    t_lg = None
                    if (need_teacher_targets or need_teacher_play) and getattr(env, "v3_compat", False):
                        vs = torch.from_numpy(env.v3_self[s:e]).to(device).view(2 * n, V3_SELF_DIM)
                        vb = torch.from_numpy(env.v3_bul[s:e]).to(device).view(2 * n, G4_MAX_BULLETS, V3_BULLET_DIM)
                        vm = torch.from_numpy(env.v3_mask[s:e]).to(device).view(2 * n, G4_MAX_BULLETS)
                        with _autocast(device, use_bf16):
                            tl, tw, _, _ = teacher(vs, vb, vm)
                        t_lg = tl.float().view(n, 2, G4_NUM_ACTIONS)
                        if fg is not None:
                            t_lg = torch.where(fg[:, None, None], mir.mirror_logits(t_lg), t_lg)
                        if buf_t_logits is not None:
                            buf_t_logits[t, s:e] = t_lg
                            buf_t_wdl[t, s:e] = F.softmax(tw.float(), -1).view(n, 2, 3)

                    def override(code: int, net: nn.Module, temp: float = 1.0, value: bool = False):
                        ei_t, si_t, ei, _ = tiers[code][bk]
                        if ei.size == 0:
                            return
                        ps, pb, pm = buf_s[t, s + ei_t, si_t], buf_b[t, s + ei_t, si_t], buf_m[t, s + ei_t, si_t]
                        ofn = opp_roll_fwd.get(code, net.forward_rollout)
                        with _autocast(device, use_bf16):
                            ol, ow, _ = ofn(ps, pb, pm)
                        lg[ei_t, si_t] = ol.float() / temp
                        if value:
                            wdl_p[ei_t, si_t] = F.softmax(ow.float(), -1)

                    if len(pool) > 0:
                        override(OWNER_PFSP, pfsp_opp)
                        override(OWNER_DIV, div_opp, temp=args.div_tau)
                    override(OWNER_EM, expl_main, value=True)
                    override(OWNER_EA, expl_agg, value=True)
                    if t_lg is not None and lay["teach"] > 0:
                        ei_t, si_t, ei, _ = tiers[OWNER_TEACH][bk]
                        if ei.size:
                            lg[ei_t, si_t] = t_lg[ei_t, si_t]

                    logp_all = F.log_softmax(lg, -1)
                    probs_roll = logp_all.exp().view(2 * n, G4_NUM_ACTIONS)
                    if not torch.isfinite(probs_roll).all():
                        probs_roll = torch.nan_to_num(probs_roll, nan=1.0 / G4_NUM_ACTIONS, posinf=1.0, neginf=0.0).clamp(min=0.0)
                        probs_roll = probs_roll / probs_roll.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    act = torch.multinomial(probs_roll, 1).view(n, 2)
                    if sch["teacher_prob"] > 0 and t_lg is not None:
                        a_t = torch.multinomial(F.softmax(t_lg, -1).view(2 * n, G4_NUM_ACTIONS), 1).view(n, 2)
                        use_t = (torch.rand((n, 2), device=device) < sch["teacher_prob"]) & main_mask_bank[bk]
                        act = torch.where(use_t, a_t, act)
                        ep["teach_ctrl"] += int(use_t.sum().item())
                    buf_logp[t, s:e] = logp_all.gather(2, act.unsqueeze(2)).squeeze(2)
                    buf_wdl[t, s:e] = wdl_p
                    buf_logits[t, s:e] = lg.to(torch.float16)
                    acts_obs = act.to(torch.int32).cpu().numpy()
                    acts_env = np.where(flip_bk[:, None], PERM_ACT[acts_obs], acts_obs).astype(np.int32)
                    finish_pending()
                    _, _, ei_s, si_s = tiers[OWNER_SCR][bk]
                    if ei_s.size:
                        lo_l, hi_l = int(ei_s.min()), int(ei_s.max()) + 1
                        a0 = env.scripted_actions_range(0, 2, s + lo_l, s + hi_l)
                        a1 = env.scripted_actions_range(1, 2, s + lo_l, s + hi_l)
                        off = ei_s - lo_l
                        a_scr = np.where(si_s == 0, a0[off], a1[off])
                        acts_env[ei_s, si_s] = a_scr
                        acts_obs[ei_s, si_s] = np.where(flip_bk[ei_s], PERM_ACT[a_scr], a_scr)
                    buf_act[t, s:e] = acts_obs
                    mm = main_mask_np[bk]
                    ep["main_seats"] += int(mm.sum())
                    alive_m = mm & (buf_alive[t, s:e] > 0)
                    ep["acts"] += int(alive_m.sum())
                    ep["fire"] += int((acts_obs[alive_m] & 1).sum())
                    prev_nat = env.is_natural[s:e].copy()
                    env.step_bank_async(bk, acts_env)
                    pending = (bk, t, prev_nat)
            finish_pending()

            # tail bootstrap (all banks complete; apply current episode flips)
            ts_all = torch.from_numpy(env.self_obs).to(device)
            tb_all = torch.from_numpy(env.bul_obs).to(device)
            tm_all = torch.from_numpy(env.bul_mask).to(device)
            if args.mirror_aug and ep_flip.any():
                f_all = torch.from_numpy(np.flatnonzero(ep_flip)).to(device)
                ts_all[f_all] = mir.mirror_self(ts_all[f_all])
                tb_all[f_all] = mir.mirror_bul(tb_all[f_all])
            with _autocast(device, use_bf16):
                _, l_wdl, _ = model.forward_rollout(ts_all.view(2 * N, G4_SELF_DIM),
                                                    tb_all.view(2 * N, G4_MAX_BULLETS, G4_BULLET_DIM),
                                                    tm_all.view(2 * N, G4_MAX_BULLETS))
            last_wdl = F.softmax(l_wdl.float(), -1).view(N, 2, 3)
            for code, net in ((OWNER_EM, expl_main), (OWNER_EA, expl_agg)):
                ei, si = np.nonzero(owner == code)
                if ei.size:
                    ei_t, si_t = torch.from_numpy(ei).to(device), torch.from_numpy(si.astype(np.int64)).to(device)
                    with _autocast(device, use_bf16):
                        _, ow, _ = net.forward_rollout(ts_all[ei_t, si_t], tb_all[ei_t, si_t], tm_all[ei_t, si_t])
                    last_wdl[ei_t, si_t] = F.softmax(ow.float(), -1)
            tail_pose = env.poses.copy()
            tail_alive = (env.self_obs[:, :, IDX_OWN_ALIVE] > 0.5)
        t_col = time.perf_counter() - t_c0
        buf_act_g.copy_(torch.from_numpy(buf_act))

        if ep["pfsp_g"] > 0:
            pool.update_score(pfsp_idx, ep["pfsp_w"], ep["pfsp_g"])
        if ep["em_g"] > 0:
            state["em_wr"] = 0.85 * state["em_wr"] + 0.15 * ep["em_w"] / ep["em_g"]
        if ep["ea_g"] > 0:
            state["ea_wr"] = 0.85 * state["ea_wr"] + 0.15 * ep["ea_w"] / ep["ea_g"]

        # ---------------- targets
        t_o0 = time.perf_counter()
        wdl_np = buf_wdl.cpu().numpy()
        eff_rew = buf_rew.copy()
        seat_c = np.full((N, 2), args.contempt_c, np.float32)
        ea_e, ea_s = np.nonzero(owner == OWNER_EA)
        if ea_e.size:
            seat_c[ea_e, ea_s] = -args.agg_draw_reward
            dr = (buf_done[:, ea_e] != 0) & (np.abs(eff_rew[:, ea_e, ea_s]) < 0.5)
            sub = eff_rew[:, ea_e, ea_s]
            sub[dr] = args.agg_draw_reward
            eff_rew[:, ea_e, ea_s] = sub
        wdl_tgt, adv = compute_wdl_gae(wdl_np, last_wdl.cpu().numpy(), buf_rew, buf_done, eff_rew, seat_c, args.gae_lambda)
        poses_full = np.concatenate([buf_pose, tail_pose[None]], 0)
        labels = compute_aux_labels(buf_act, buf_done, buf_died, buf_alive, poses_full, buf_rew)
        if args.mirror_aug and buf_flip.any():
            fm = buf_flip != 0
            labels["opp_delta"][fm] = labels["opp_delta"][fm] * SIGN_OPP_DELTA

        own_alive_main = (owner[None] == OWNER_MAIN) & (buf_alive > 0)
        u_pred = (wdl_np[..., 0] - wdl_np[..., 2])[own_alive_main]
        u_tgt = (wdl_tgt[..., 0] - wdl_tgt[..., 2])[own_alive_main]
        ev_wdl = 1.0 - float(np.var(u_tgt - u_pred)) / max(float(np.var(u_tgt)), 1e-6) if u_tgt.size > 10 else 0.0

        # CAPS previous-step tensors
        prev_logits = torch.cat([carry_logits.unsqueeze(0), buf_logits[:-1]], 0)
        prev_act = torch.cat([carry_act.unsqueeze(0), buf_act_g[:-1]], 0)
        done_g = torch.from_numpy(buf_done.astype(np.int64)).to(device)
        prev_done = torch.cat([carry_done.unsqueeze(0), done_g[:-1]], 0).unsqueeze(-1).expand(T, N, 2)
        prev_valid = torch.ones((T, N, 2), dtype=torch.bool, device=device)
        if not carry_valid:
            prev_valid[0] = False
        calm = calm_mask_torch(buf_s, buf_act_g, prev_act, prev_done, prev_valid)

        def gather(code: int, with_teacher: bool, with_caps: bool) -> dict:
            flat_owner = np.broadcast_to(owner[None], (T, N, 2)).reshape(-1)
            ix = np.flatnonzero(flat_owner == code)
            ix_t = torch.from_numpy(ix).to(device)
            tg = lambda a: torch.from_numpy(np.ascontiguousarray(a.reshape((-1,) + a.shape[3:])[ix])).to(device)
            d = {
                "s": buf_s.view(-1, G4_SELF_DIM).index_select(0, ix_t),
                "b": buf_b.view(-1, G4_MAX_BULLETS, G4_BULLET_DIM).index_select(0, ix_t),
                "m": buf_m.view(-1, G4_MAX_BULLETS).index_select(0, ix_t),
                "act": buf_act_g.view(-1).index_select(0, ix_t),
                "logp_old": buf_logp.view(-1).index_select(0, ix_t),
                "adv": tg(adv), "wdl_tgt": tg(wdl_tgt), "alive": tg(buf_alive.astype(np.float32)),
                "death": tg(labels["death"]), "death_m": tg(labels["death_m"]),
                "opp_act": tg(labels["opp_act"]), "opp_act_m": tg(labels["opp_act_m"]),
                "opp_delta": tg(labels["opp_delta"]), "opp_delta_m": tg(labels["opp_delta_m"]),
            }
            if with_teacher and buf_t_logits is not None:
                d["t_logits"] = buf_t_logits.view(-1, G4_NUM_ACTIONS).index_select(0, ix_t)
                d["t_wdl"] = buf_t_wdl.view(-1, 3).index_select(0, ix_t)
            if with_caps:
                d["prev_logits"] = prev_logits.reshape(-1, G4_NUM_ACTIONS).index_select(0, ix_t)
                d["calm"] = calm.reshape(-1).index_select(0, ix_t)
            return d

        base_cfg = {
            "use_bf16": use_bf16, "mirror": False, "mirror_coef": args.mirror_coef if args.mirror_aug else 0.0,
            "minibatch_size": args.minibatch_size, "clip_eps": args.clip_eps, "vf_coef": args.vf_coef,
            "aux_coef": args.aux_coef, "ent_coef": ent_coef, "max_grad_norm": args.max_grad_norm,
            "target_kl": args.target_kl, "k0_aux_coef": args.k0_aux_coef, "caps_coef": args.caps_coef,
            "teacher_temp": args.teacher_temp, "logit_l2": args.logit_l2,
            "min_samples": 64,
        }
        main_data = gather(OWNER_MAIN, True, args.caps_coef > 0)
        k0_paired_mir = bool(args.mirror_aug and sch["distill_only"])
        main_mbs = max(256, args.minibatch_size // 2) if k0_paired_mir else args.minibatch_size
        cfg_main = dict(base_cfg, mirror=k0_paired_mir, minibatch_size=main_mbs,
                        epochs=args.ppo_epochs if not sch["distill_only"] else args.k0_epochs,
                        ema_beta=state["ema_beta"] if state["ema_started"] else 0.0,
                        lam_pol=sch["lam_pol"], lam_val=sch["lam_val"], distill_only=sch["distill_only"],
                        train_fn=train_fwd, pol_fn=pol_fwd, ema_pol_fn=ema_pol_fwd)
        stats = ppo_update(model, ema_model if state["ema_started"] else None, opt, mir, main_data, cfg_main)
        del main_data

        if state["ema_started"]:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(1.0 - args.ema_tau).add_(pm.detach(), alpha=args.ema_tau)
                ema_model.project_hypersphere_()
            if stats["kl_ema"] > 2.0 * args.ema_target_kl:
                state["ema_beta"] = min(args.ema_beta_max, state["ema_beta"] * 1.35)
            elif 0.0 < stats["kl_ema"] < 0.5 * args.ema_target_kl:
                state["ema_beta"] = max(args.ema_beta_min, state["ema_beta"] / 1.35)

        # ---------------- exploiters (only once PPO is active)
        if not sch["distill_only"]:
            for code, net, tfn, o, key in ((OWNER_EM, expl_main, em_train_fwd, em_opt, "em"),
                                           (OWNER_EA, expl_agg, ea_train_fwd, ea_opt, "ea")):
                if lay[key] == 0:
                    continue
                state[f"{key}_age"] += 1
                d = gather(code, False, False)
                cfg_e = dict(base_cfg, epochs=max(1, min(2, args.ppo_epochs)), ema_beta=0.0, lam_pol=0.0, lam_val=0.0,
                             distill_only=False, caps_coef=0.0, minibatch_size=max(256, args.minibatch_size // 4),
                             clip_eps=min(args.clip_eps, 0.15), ent_coef=max(ent_coef, 0.002), target_kl=0.012,
                             train_fn=tfn)
                ppo_update(net, None, o, mir, d, cfg_e)
                del d
                grad_thr = 0.505 if key == "em" else 0.48
                if state[f"{key}_age"] >= args.expl_min_age and state[f"{key}_wr"] >= grad_thr:
                    pool.add(upd, jf, net.state_dict(), tag=f"expl_{key}")
                    state[f"{key}_grads"] += 1
                    reset = True
                else:
                    reset = state[f"{key}_age"] >= args.expl_max_age
                if reset:
                    net.load_state_dict(model.state_dict())
                    o.state.clear()
                    state[f"{key}_age"] = 0
                    state[f"{key}_wr"] = 0.5

        # ---------------- PPG
        ppg_stats = {}
        if ppg_buf is not None and not sch["distill_only"]:
            ppg_buf.add(buf_s, buf_b, buf_m, buf_act, buf_alive, buf_done, buf_died, buf_rew, buf_pose, tail_pose, wdl_tgt, flip=buf_flip)
            if ppg_buf.full():
                ppg_cfg = {"use_bf16": use_bf16, "minibatch_size": args.ppg_minibatch_size, "epochs1": args.ppg_epochs1,
                           "epochs2": args.ppg_epochs2, "beta_clone": args.ppg_beta_clone, "wdl_coef2": 0.5,
                           "aux_coef2": 0.3, "aux_coef1": 1.0, "mc_weight": args.ppg_mc_weight,
                           "max_grad_norm": args.max_grad_norm, "min_samples": 256, "sym_clone": bool(args.mirror_aug),
                           "train_fn": train_fwd, "pol_fn": pol_fwd, "stem_fn": stem_fwd, "val_step_fn": val_step_fwd}
                ppg_stats = ppg_aux_phase(model, aux_opt, mir, ppg_buf, ppg_cfg, device)
                ppg_buf.clear()
        elif ppg_buf is not None:
            ppg_buf.clear()

        # carry for CAPS continuity
        carry_logits.copy_(buf_logits[-1])
        carry_act.copy_(buf_act_g[-1])
        carry_done.copy_(torch.from_numpy(buf_done[-1].astype(np.int64)).to(device))
        carry_valid = True

        t_opt = time.perf_counter() - t_o0
        t_upd = time.perf_counter() - t_u0
        state["jf"] += jf_per_upd
        state["upd"] = upd
        if state["ema_started"] and upd % args.snapshot_every == 0:
            pool.add(upd, state["jf"], ema_model.state_dict(), tag="ema_hist")

        # ---------------- logging / eval / checkpoint
        is_last = upd == total_updates
        if upd % args.log_every == 0 or upd == start_upd or is_last:
            jfps = jf_per_upd / max(t_upd, 1e-6)
            al0 = np.flatnonzero(((owner == OWNER_MAIN) & (buf_alive[0] > 0)).reshape(-1))
            if al0.size >= 16:
                ix0 = torch.from_numpy(al0[:2048]).to(device)
                mir_sym_kl, mir_sym_ag = measure_mirror_sym(
                    model,
                    buf_s[0].view(-1, G4_SELF_DIM).index_select(0, ix0),
                    buf_b[0].view(-1, G4_MAX_BULLETS, G4_BULLET_DIM).index_select(0, ix0),
                    buf_m[0].view(-1, G4_MAX_BULLETS).index_select(0, ix0),
                    mir, use_bf16, pol_fn=pol_fwd,
                )
            else:
                mir_sym_kl, mir_sym_ag = 0.0, 1.0
            rec = {
                "upd": upd, "joint_frames": state["jf"], "stage": sch["stage"], "elapsed_s": round(time.perf_counter() - t_start, 1),
                "jfps": round(jfps, 1), "t_col_s": round(t_col, 3), "t_opt_s": round(t_opt, 3), "lr": lr_now,
                "teacher_prob": round(sch["teacher_prob"], 4), "lam_pol": round(sch["lam_pol"], 4), "lam_val": round(sch["lam_val"], 4),
                "ev_wdl": round(ev_wdl, 4), "ema_beta": round(state["ema_beta"], 5),
                "mir_sym_kl": round(mir_sym_kl, 5), "mir_sym_ag": round(mir_sym_ag, 4),
                "nat_to_pct": round(100.0 * ep["nat_to"] / max(1, ep["nat"]), 2), "all_to_pct": round(100.0 * ep["all_to"] / max(1, ep["all"]), 2),
                "eps": ep["all"], "fire_pct": round(100.0 * ep["fire"] / max(1, ep["acts"]), 1),
                "teach_ctrl_pct": round(100.0 * ep["teach_ctrl"] / max(1, ep["main_seats"]), 1),
                "calm_pct": round(100.0 * float(calm.float().mean().item()), 1),
                "em_wr": round(state["em_wr"], 3), "ea_wr": round(state["ea_wr"], 3),
                "em_grads": state["em_grads"], "ea_grads": state["ea_grads"], "snaps": len(pool), "rss_mb": round(rss_mb(), 1),
                "vram_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else 0.0,
            }
            rec.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in stats.items()})
            rec.update(ppg_stats)
            if args.eval_every > 0 and (upd % args.eval_every == 0 or is_last) and not args.no_eval:
                ev_thr = min(16, args.num_threads)
                rec["eval_scripted"] = eval_match(model, "scripted", None, env_factory, device, args.eval_games, ev_thr, 880001, use_bf16=use_bf16)
                rec["eval_vs_start"] = eval_match(model, "g4", start_model, env_factory, device, args.eval_games, ev_thr, 890001, use_bf16=use_bf16)
                if has_teacher:
                    rec["eval_vs_teacher"] = eval_match(model, "teacher", teacher, env_factory, device, args.eval_games, ev_thr, 900001, use_bf16=use_bf16)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            ev = ""
            for key, lab in (("eval_scripted", "scr"), ("eval_vs_start", "vsStart"), ("eval_vs_teacher", "vsTeacher")):
                if key in rec:
                    e_ = rec[key]
                    ev += f" | {lab}:{100 * e_['score_rate']:.1f}%({e_['wins']}/{e_['losses']}/{e_['draws']},to={e_['timeouts']},flip={e_['flip_rate']:.3f})"
            print(
                f"[{upd:5d}/{total_updates}] {sch['stage']} jf={state['jf']:,} jfps={jfps:,.0f} evW={ev_wdl:.2f} "
                f"pg={stats['pg']:+.4f} klO={stats['kl_old']:.4f} clp={stats['clip']:.3f}({stats['n_mb']}) "
                f"wdl={stats['wdl_ce']:.3f} ent={stats['ent']:.2f} klE={stats['kl_ema']:.4f}(b={state['ema_beta']:.3f}) "
                f"kick={stats['kick_pol']:.3f}/{stats['kick_val']:.3f} mir={mir_sym_kl:.4f}({100 * mir_sym_ag:.0f}%) "
                f"natTO={rec['nat_to_pct']:.1f}% em={100 * state['em_wr']:.0f}%({state['em_grads']}) "
                f"ea={100 * state['ea_wr']:.0f}%({state['ea_grads']}) rss={rec['rss_mb']:.0f}MB"
                + (f" ppg[wdl={ppg_stats.get('ppg_wdl1', 0):.3f}->{ppg_stats.get('ppg_wdl2', 0):.3f} kl={ppg_stats.get('ppg_clone_kl', 0):.4f} {ppg_stats.get('ppg_s', 0)}s]" if ppg_stats else "")
                + ev,
                flush=True,
            )
            last_stats = rec

        if upd % args.save_every == 0 or is_last:
            payload = {
                "upd": upd, "joint_frames": state["jf"], "model_config": cfg_m, "args": vars(args),
                "model": model.state_dict(), "ema_model": ema_model.state_dict(),
                "optimizer": opt.state_dict(), "aux_optimizer": aux_opt.state_dict(),
                "em_optimizer": em_opt.state_dict(), "ea_optimizer": ea_opt.state_dict(),
                "expl_main": expl_main.state_dict(), "expl_agg": expl_agg.state_dict(),
                "pool": pool.items, "trainer_state": dict(state),
            }
            tmp = out_dir / "latest.pt.tmp"
            torch.save(payload, tmp)
            tmp.replace(out_dir / "latest.pt")
            model.export_v4net4_bin(out_dir / "latest.v4net4")
            ema_model.export_v4net4_bin(out_dir / "latest_ema.v4net4")
            ms_every = max(1, int(args.milestone_every_jf))
            prev_ms_bucket = int(state.get("last_ms_bucket", (state["jf"] - jf_per_upd) // ms_every))
            cur_ms_bucket = state["jf"] // ms_every
            if cur_ms_bucket > prev_ms_bucket or is_last:
                state["last_ms_bucket"] = cur_ms_bucket
                tag = f"ms_{state['jf'] // 1_000_000}M"
                torch.save({"upd": upd, "joint_frames": state["jf"], "model_config": cfg_m,
                            "model": model.state_dict(), "ema_model": ema_model.state_dict()}, ckpt_dir / f"{tag}.pt")
                model.export_v4net4_bin(ckpt_dir / f"{tag}.v4net4")
                ema_model.export_v4net4_bin(ckpt_dir / f"{tag}_ema.v4net4")
                removed = prune_milestones(ckpt_dir, args.keep_milestones)
                if removed:
                    print(f"[disk] pruned old milestones: {removed}", flush=True)

    env.close()
    if ppg_buf is not None:
        ppg_buf.close()
    print(f"Gen4 training finished -> {out_dir}", flush=True)
    return {"state": state, "last": last_stats}


# =============================================================================================
# CLI
# =============================================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tank Trouble Gen 4 V4-Hydra-SimBa Kickstart+PPO+PPG trainer")
    p.add_argument("--make-soup", type=str, nargs="+", default=None, metavar=("OUT", "CKPT"),
                   help="Standalone: average checkpoints: --make-soup out.pt ck1.pt ck2.pt ...")
    p.add_argument("--soup-key", type=str, default="ema_model")
    p.add_argument("--out-dir", type=str, default="runs/g4_hydra")
    p.add_argument("--dll", type=str, default=None)
    # model
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--stem-blocks", type=int, default=2)
    p.add_argument("--policy-blocks", type=int, default=2)
    p.add_argument("--value-blocks", type=int, default=2)
    p.add_argument("--act-kind", type=int, default=0, choices=[0, 1], help="0=SCReLU, 1=ClippedSiLU")
    p.add_argument("--qat", action="store_true")
    p.add_argument("--init-weights", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--reset-opt", action="store_true")
    # env / rollout
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--num-threads", type=int, default=60)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-joint-frames", type=int, default=2_000_000_000)
    p.add_argument("--max-updates", type=int, default=0, help="Stop after this many updates (0 = until total)")
    p.add_argument("--close-snap-prob", type=float, default=0.20)
    p.add_argument("--close-synth-prob", type=float, default=0.15)
    p.add_argument("--cap750-prob", type=float, default=0.75)
    p.add_argument("--contempt-c", type=float, default=0.0)
    p.add_argument("--obsnorm-frames", type=int, default=1_000_000)
    # optimisation
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--k0-lr", type=float, default=1.5e-4, help="Supervised K0 distillation LR")
    p.add_argument("--lr-end", type=float, default=6e-6)
    p.add_argument("--lr-ramp-updates", type=int, default=12)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--aux-coef", type=float, default=0.15)
    p.add_argument("--ent-start", type=float, default=0.003)
    p.add_argument("--ent-end", type=float, default=0.001)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=8192, help="Per-minibatch originals (x2 with mirror aug)")
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", type=str, default="reduce-overhead")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=4042)
    # EMAgnet
    p.add_argument("--ema-tau", type=float, default=0.005)
    p.add_argument("--ema-beta-init", type=float, default=0.05)
    p.add_argument("--ema-beta-min", type=float, default=0.005)
    p.add_argument("--ema-beta-max", type=float, default=0.25)
    p.add_argument("--ema-target-kl", type=float, default=0.018)
    p.add_argument("--ema-start-jf", type=int, default=0, help="EMAgnet start when not kickstarting")
    p.add_argument("--ema-on-jf", type=int, default=50_000_000, help="EMAgnet start when kickstarting")
    # kickstarting
    p.add_argument("--kickstart-v3-pt", type=str, default=None)
    p.add_argument("--kickstart-k0-jf", type=int, default=15_000_000)
    p.add_argument("--kickstart-end-jf", type=int, default=150_000_000)
    p.add_argument("--kickstart-val-end-jf", type=int, default=100_000_000)
    p.add_argument("--kick-pol-coef", type=float, default=0.35)
    p.add_argument("--kick-val-coef", type=float, default=0.25)
    p.add_argument("--teacher-temp", type=float, default=1.3)
    p.add_argument("--logit-l2", type=float, default=2e-4)
    p.add_argument("--k0-aux-coef", type=float, default=0.3)
    p.add_argument("--k0-epochs", type=int, default=2)
    # mirror / CAPS
    p.add_argument("--no-mirror-aug", dest="mirror_aug", action="store_false")
    p.add_argument("--mirror-coef", type=float, default=0.015)
    p.add_argument("--caps-coef", type=float, default=0.004)
    # PPG
    p.add_argument("--ppg-every", type=int, default=16, help="0 disables PPG")
    p.add_argument("--ppg-epochs1", type=int, default=6)
    p.add_argument("--ppg-epochs2", type=int, default=2)
    p.add_argument("--ppg-beta-clone", type=float, default=1.5)
    p.add_argument("--ppg-lr", type=float, default=5e-5)
    p.add_argument("--ppg-minibatch-size", type=int, default=32768)
    p.add_argument("--ppg-env-frac", type=float, default=0.25, help="Fraction of envs whose full timelines enter the PPG buffer")
    p.add_argument("--ppg-mc-weight", type=float, default=0.5)
    p.add_argument("--ppg-storage", type=str, default="pinned", choices=["cpu", "pinned", "shm"])
    p.add_argument("--shm-dir", type=str, default="/dev/shm")
    # league
    p.add_argument("--pfsp-frac", type=float, default=0.30)
    p.add_argument("--main-expl-frac", type=float, default=0.10)
    p.add_argument("--agg-expl-frac", type=float, default=0.10)
    p.add_argument("--scripted-frac", type=float, default=0.03)
    p.add_argument("--div-ema-frac", type=float, default=0.02)
    p.add_argument("--div-tau", type=float, default=1.5)
    p.add_argument("--teacher-spar-frac", type=float, default=0.0)
    p.add_argument("--em-lr-mult", type=float, default=1.2)
    p.add_argument("--agg-draw-reward", type=float, default=-0.30)
    p.add_argument("--expl-min-age", type=int, default=80)
    p.add_argument("--expl-max-age", type=int, default=180)
    p.add_argument("--max-snapshots", type=int, default=64)
    p.add_argument("--snapshot-every", type=int, default=60)
    # logging / eval / disk
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-games", type=int, default=200)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--milestone-every-jf", type=int, default=250_000_000)
    p.add_argument("--keep-milestones", type=int, default=2)
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.make_soup:
        assert len(args.make_soup) >= 2, "--make-soup OUT CKPT1 [CKPT2 ...]"
        make_soup(args.make_soup[0], args.make_soup[1:], args.soup_key)
        return
    train(args)


if __name__ == "__main__":
    main()
