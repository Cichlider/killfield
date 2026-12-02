"""Gen 4 `V4-Hydra-SimBa` network (V4NET004) + `G4JointQHead` (V4QMAT02).

Bit-exact PyTorch counterpart of GEN4_ABI_SPEC.md §4:
- frozen symmetric ObsNorm buffers (obs_mean / obs_inv_std) applied to self_obs before bul_q and in_fc;
- 4-head tank-conditioned bullet attention with a learnable sink key (sink value = 0) + max pool;
- input projection ``x = hnorm(in_scale * in_fc(joined))``;
- SimBaV2 hyperspherical LERP residual blocks with SCReLU (or ClippedSiLU), split into
  shared stem / policy tower / value tower;
- exact W8A8 QAT fake-quant (per-row INT8 weights, per-group-128 UINT8 / fixed-range 1/255 activations)
  whose forward VALUE reproduces the integer kernel formula of §4.2 (integer dots are exact in FP32);
- training-only aux heads on h_val: aux_death(8), aux_opp_act(18), aux_opp_delta(4).

Configs: Flagship ``V4-Hydra-SimBa`` (H=512, 2+2+2) = 3,465,462 exported params (13,861,920 bytes);
Companion ``V4-FastRoll`` (H=256, 3+0+0) = 578,806 exported params (2,315,296 bytes).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

G4_SCHEMA_VERSION = 4
G4_SELF_DIM = 272
G4_MAX_BULLETS = 10
G4_BULLET_DIM = 28
G4_BULLET_HIDDEN = 96
G4_ATTN_HEADS = 4
G4_HEAD_DIM = G4_BULLET_HIDDEN // G4_ATTN_HEADS  # 24
G4_NUM_ACTIONS = 18
G4_DEFAULT_HIDDEN = 512
G4_DEFAULT_STEM = 2
G4_DEFAULT_POLICY = 2
G4_DEFAULT_VALUE = 2
G4_WDL_DIM = 3
G4_NET_INPUT = G4_SELF_DIM + 2 * G4_BULLET_HIDDEN  # 464
G4_QUANT_GROUP = 128
G4_NET_MAGIC = b"V4NET004"
G4_QMAT_MAGIC = b"V4QMAT02"
G4_HEADER_INTS = 16
G4_HEADER_BYTES = 8 + 4 * G4_HEADER_INTS  # 72
INV_SQRT24 = 0.20412414523  # 1/sqrt(24) as written in the ABI (float32)

AUX_DEATH_DIM = 8  # [own_6, own_12, own_24, own_48, opp_6, opp_12, opp_24, opp_48]
AUX_OPP_DELTA_DIM = 4  # [dx_ego, dy_ego, dtheta, fired_6t(logit)]
DEATH_HORIZONS = (6, 12, 24, 48)

# Exact exported FP32 param counts (GEN4_ABI_SPEC §4.3)
EXPECTED_EXPORT_PARAMS = {
    (512, 2, 2, 2): 3_465_462,
    (256, 3, 0, 0): 578_806,
}


def expected_param_count(hidden_dim: int, stem: int, pol: int, val: int) -> int:
    H = hidden_dim
    obs = 2 * G4_SELF_DIM
    bul = (
        G4_BULLET_HIDDEN * G4_BULLET_DIM + G4_BULLET_HIDDEN
        + G4_BULLET_HIDDEN * G4_BULLET_HIDDEN + G4_BULLET_HIDDEN
        + G4_BULLET_HIDDEN * G4_SELF_DIM + G4_BULLET_HIDDEN
        + 2 * (G4_BULLET_HIDDEN * G4_BULLET_HIDDEN + G4_BULLET_HIDDEN)
        + G4_BULLET_HIDDEN
    )
    inp = H * G4_NET_INPUT + H + H
    blk = 2 * H * H + 4 * H
    heads = (G4_NUM_ACTIONS + G4_WDL_DIM + 1) * H + (G4_NUM_ACTIONS + G4_WDL_DIM + 1)
    return obs + bul + inp + (stem + pol + val) * blk + heads


def expected_file_bytes(hidden_dim: int, stem: int, pol: int, val: int) -> int:
    return G4_HEADER_BYTES + 4 * expected_param_count(hidden_dim, stem, pol, val)


# ---------------------------------------------------------------------------------------------
# Elementwise math (always FP32)
# ---------------------------------------------------------------------------------------------
def g4_act(z: torch.Tensor, act_kind: int) -> torch.Tensor:
    if act_kind == 0:
        c = z.clamp(0.0, 1.0)
        return c * c
    return (z / (1.0 + torch.exp(-z))).clamp(-0.28, 4.0)


def hnorm(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _ste(value: torch.Tensor, surrogate: torch.Tensor) -> torch.Tensor:
    """Forward value == ``value`` exactly; gradient flows through ``surrogate``."""
    return surrogate + (value - surrogate).detach()


# ---------------------------------------------------------------------------------------------
# Exact W8A8 fake-quant (GEN4_ABI_SPEC §4.2)
# ---------------------------------------------------------------------------------------------
def quantize_weight_rows(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8: returns (w_q integer-valued float32 [H, K], w_scale [H])."""
    w = w.float()
    w_scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    w_q = torch.round(w / w_scale.unsqueeze(1)).clamp(-127.0, 127.0)
    return w_q, w_scale


def quantize_act_groups(x: torch.Tensor, group: int = G4_QUANT_GROUP) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group asymmetric UINT8: x [B, K] -> (x_q [B, G, group], a_scale [B, G], lo [B, G])."""
    x = x.float()
    B, K = x.shape
    assert K % group == 0, f"dim {K} not divisible by quant group {group}"
    xg = x.view(B, K // group, group)
    lo = xg.amin(dim=-1)
    hi = xg.amax(dim=-1)
    a_scale = (hi - lo).clamp(min=1e-6) / 255.0
    x_q = torch.round((xg - lo.unsqueeze(-1)) / a_scale.unsqueeze(-1)).clamp(0.0, 255.0)
    return x_q, a_scale, lo


def qlinear_group_exact(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor,
                        group: int = G4_QUANT_GROUP) -> torch.Tensor:
    """Integer-kernel formula: y = b + w_scale * sum_g(a_scale[g]*dot_u8_i8 + lo[g]*rowsum_g(W_q)).

    The per-group integer dots (<= 255*127*128) are exact in FP32, so the result matches an explicit
    uint8 x int8 -> int32 reference bit-for-bit when the same FP32 op order is used.
    """
    x_q, a_scale, lo = quantize_act_groups(x, group)
    H, K = w_q.shape
    G = K // group
    wg = w_q.view(H, G, group)
    dots = torch.einsum("bgc,hgc->bgh", x_q, wg)  # [B, G, H] exact integers
    rowsum = wg.sum(dim=-1).transpose(0, 1).contiguous()  # [G, H] exact integers
    acc = torch.zeros((x.shape[0], H), dtype=torch.float32, device=x.device)
    for g in range(G):
        t1 = a_scale[:, g : g + 1] * dots[:, g, :]
        t2 = lo[:, g : g + 1] * rowsum[g].unsqueeze(0)
        acc = acc + (t1 + t2)
    return bias.float().unsqueeze(0) + w_scale.unsqueeze(0) * acc


def qlinear_fixed255_exact(a: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """SCReLU fc2: a_q = round(a*255); y = b + (w_scale/255) * dot_u8_i8(a_q, W_q)."""
    a_q = torch.round(a.float() * 255.0).clamp(0.0, 255.0)
    dots = a_q @ w_q.t()  # exact (<= 255*127*512 < 2^24)
    return bias.float().unsqueeze(0) + (w_scale / 255.0).unsqueeze(0) * dots


def fake_quant_groups(x: torch.Tensor, group: int = G4_QUANT_GROUP) -> torch.Tensor:
    x_q, a_scale, lo = quantize_act_groups(x, group)
    deq = (x_q * a_scale.unsqueeze(-1) + lo.unsqueeze(-1)).view_as(x)
    return _ste(deq, x.float())


def fake_quant_weight(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_q, w_scale = quantize_weight_rows(w.detach())
    w_deq = w_q * w_scale.unsqueeze(1)
    return _ste(w_deq, w.float()), w_q, w_scale


# ---------------------------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------------------------
class SimBaBlock(nn.Module):
    """x_next = hnorm(x + alpha_c * (hnorm(fc2(act(s1 * fc1(x)))) - x))."""

    def __init__(self, dim: int, act_kind: int = 0) -> None:
        super().__init__()
        self.dim = dim
        self.act_kind = int(act_kind)
        self.fc1 = _ortho_init(nn.Linear(dim, dim), gain=1.0)
        self.s1 = nn.Parameter(torch.ones(dim))
        self.fc2 = _ortho_init(nn.Linear(dim, dim), gain=1.0)
        self.alpha = nn.Parameter(torch.full((dim,), 0.25))
        self.qat_enabled = False

    @torch.no_grad()
    def project_hypersphere_(self) -> None:
        for lin in (self.fc1, self.fc2):
            w = lin.weight
            w.div_(w.norm(dim=1, keepdim=True).clamp(min=1e-6))
        self.alpha.clamp_(0.01, 0.99)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        alpha_c = self.alpha.float().clamp(0.01, 0.99)
        if not self.qat_enabled:
            a = g4_act(self._fc1_float(x), self.act_kind)
            y2 = self._fc2_float(a)
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                a = g4_act(self._fc1_qat(x), self.act_kind)
                y2 = self._fc2_qat(a)
        u = hnorm(y2)
        return hnorm(x + alpha_c * (u - x))

    # --- float path (GEMMs may run under BF16 autocast; elementwise math in FP32) ---
    def _fc1_float(self, x: torch.Tensor) -> torch.Tensor:
        return self.s1.float() * self.fc1(x).float()

    def _fc2_float(self, a: torch.Tensor) -> torch.Tensor:
        return self.fc2(a).float()

    # --- exact QAT path (FP32, STE) ---
    def fc1_effective(self) -> Tuple[torch.Tensor, torch.Tensor]:
        s1 = self.s1.float()
        return s1.unsqueeze(1) * self.fc1.weight.float(), s1 * self.fc1.bias.float()

    def _fc1_qat(self, x: torch.Tensor) -> torch.Tensor:
        w_eff, b_eff = self.fc1_effective()
        w_ste, w_q, w_scale = fake_quant_weight(w_eff)
        x_ste = fake_quant_groups(x)
        surrogate = F.linear(x_ste, w_ste, b_eff)
        exact = qlinear_group_exact(x.detach(), w_q, w_scale.detach(), b_eff.detach())
        return _ste(exact, surrogate)

    def _fc2_qat(self, a: torch.Tensor) -> torch.Tensor:
        w_ste, w_q, w_scale = fake_quant_weight(self.fc2.weight)
        b = self.fc2.bias.float()
        if self.act_kind == 0:
            a_deq = torch.round(a.float() * 255.0).clamp(0.0, 255.0) / 255.0
            a_ste = _ste(a_deq, a.float())
            surrogate = F.linear(a_ste, w_ste, b)
            exact = qlinear_fixed255_exact(a.detach(), w_q, w_scale.detach(), b.detach())
        else:
            a_ste = fake_quant_groups(a)
            surrogate = F.linear(a_ste, w_ste, b)
            exact = qlinear_group_exact(a.detach(), w_q, w_scale.detach(), b.detach())
        return _ste(exact, surrogate)


class G4HydraSimBaNet(nn.Module):
    """V4-Hydra-SimBa (default 512, 2+2+2) / V4-FastRoll (256, 3+0+0)."""

    def __init__(
        self,
        hidden_dim: int = G4_DEFAULT_HIDDEN,
        stem_blocks: int = G4_DEFAULT_STEM,
        policy_blocks: int = G4_DEFAULT_POLICY,
        value_blocks: int = G4_DEFAULT_VALUE,
        act_kind: int = 0,
    ) -> None:
        super().__init__()
        assert act_kind in (0, 1), act_kind
        assert hidden_dim % G4_QUANT_GROUP == 0, "hidden_dim must be a multiple of 128 (quant group)"
        assert stem_blocks >= 1
        self.hidden_dim = int(hidden_dim)
        self.stem_blocks = int(stem_blocks)
        self.policy_blocks = int(policy_blocks)
        self.value_blocks = int(value_blocks)
        self.act_kind = int(act_kind)
        H = self.hidden_dim
        D = G4_BULLET_HIDDEN

        self.register_buffer("obs_mean", torch.zeros(G4_SELF_DIM))
        self.register_buffer("obs_inv_std", torch.ones(G4_SELF_DIM))

        self.bul_fc1 = _ortho_init(nn.Linear(G4_BULLET_DIM, D), gain=1.0)
        self.bul_fc2 = _ortho_init(nn.Linear(D, D), gain=1.0)
        self.bul_q = _ortho_init(nn.Linear(G4_SELF_DIM, D), gain=1.0)
        self.bul_k = _ortho_init(nn.Linear(D, D), gain=1.0)
        self.bul_v = _ortho_init(nn.Linear(D, D), gain=1.0)
        self.sink_k = nn.Parameter(torch.zeros(D))
        with torch.no_grad():
            self.bul_fc1.bias.fill_(0.1)
            self.bul_fc2.bias.fill_(0.1)

        self.in_fc = _ortho_init(nn.Linear(G4_NET_INPUT, H), gain=1.0)
        self.in_scale = nn.Parameter(torch.ones(H))

        self.stem = nn.ModuleList([SimBaBlock(H, act_kind) for _ in range(self.stem_blocks)])
        self.policy_tower = nn.ModuleList([SimBaBlock(H, act_kind) for _ in range(self.policy_blocks)])
        self.value_tower = nn.ModuleList([SimBaBlock(H, act_kind) for _ in range(self.value_blocks)])

        self.pol = _ortho_init(nn.Linear(H, G4_NUM_ACTIONS), gain=0.01)
        self.val_wdl = _ortho_init(nn.Linear(H, G4_WDL_DIM), gain=0.01)
        self.val_legacy = _ortho_init(nn.Linear(H, 1), gain=1.0)
        # Training-only aux heads on h_val (NOT exported)
        self.aux_death = _ortho_init(nn.Linear(H, AUX_DEATH_DIM), gain=0.1)
        self.aux_opp_act = _ortho_init(nn.Linear(H, G4_NUM_ACTIONS), gain=0.1)
        self.aux_opp_delta = _ortho_init(nn.Linear(H, AUX_OPP_DELTA_DIM), gain=0.1)
        self.project_hypersphere_()

    # ---------------------------------------------------------------- utilities
    @property
    def qat_enabled(self) -> bool:
        return bool(self.stem[0].qat_enabled)

    @qat_enabled.setter
    def qat_enabled(self, flag: bool) -> None:
        for blk in self.all_blocks():
            blk.qat_enabled = bool(flag)

    def all_blocks(self) -> List[SimBaBlock]:
        return list(self.stem) + list(self.policy_tower) + list(self.value_tower)

    @torch.no_grad()
    def project_hypersphere_(self) -> None:
        for blk in self.all_blocks():
            blk.project_hypersphere_()

    @torch.no_grad()
    def set_obs_norm(self, mean: np.ndarray | torch.Tensor, inv_std: np.ndarray | torch.Tensor) -> None:
        self.obs_mean.copy_(torch.as_tensor(np.asarray(mean, dtype=np.float32)))
        self.obs_inv_std.copy_(torch.as_tensor(np.asarray(inv_std, dtype=np.float32)))

    def config(self) -> dict:
        return {
            "hidden_dim": self.hidden_dim,
            "stem_blocks": self.stem_blocks,
            "policy_blocks": self.policy_blocks,
            "value_blocks": self.value_blocks,
            "act_kind": self.act_kind,
        }

    def stem_param_names(self) -> List[str]:
        return [n for n, _ in self.named_parameters() if n.startswith(("bul_", "sink_k", "in_fc", "in_scale", "stem."))]

    # ---------------------------------------------------------------- forward pieces
    def norm_self(self, self_obs: torch.Tensor) -> torch.Tensor:
        return (self_obs.float() - self.obs_mean) * self.obs_inv_std

    def bullet_pool(self, s: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor) -> torch.Tensor:
        B = s.shape[0]
        K = bul_obs.shape[1]
        h_b = g4_act(self.bul_fc1(bul_obs).float(), self.act_kind)
        h_b = g4_act(self.bul_fc2(h_b).float(), self.act_kind)  # [B, K, 96]
        valid = bul_mask > 0.5  # [B, K]
        has_any = valid.any(dim=1, keepdim=True)  # [B, 1]

        q = self.bul_q(s).float().view(B, G4_ATTN_HEADS, G4_HEAD_DIM)
        k = self.bul_k(h_b).float().view(B, K, G4_ATTN_HEADS, G4_HEAD_DIM)
        v = self.bul_v(h_b).float().view(B, K, G4_ATTN_HEADS, G4_HEAD_DIM)
        sink = self.sink_k.float().view(G4_ATTN_HEADS, G4_HEAD_DIM)

        neg = torch.finfo(torch.float32).min
        with torch.autocast(device_type=s.device.type, enabled=False):  # scores / softmax strictly FP32
            sc = torch.einsum("bhd,bkhd->bhk", q, k) * INV_SQRT24  # [B, 4, K]
            sc_sink = (q * sink.unsqueeze(0)).sum(-1, keepdim=True) * INV_SQRT24  # [B, 4, 1]
            sc = sc.masked_fill(~valid.unsqueeze(1), neg)
            att = torch.softmax(torch.cat([sc_sink, sc], dim=-1), dim=-1)[..., 1:]  # drop sink (V_sink = 0)
            att = att * valid.unsqueeze(1).to(att.dtype)
            z_attn = torch.einsum("bhk,bkhd->bhd", att, v).reshape(B, G4_BULLET_HIDDEN)

        h_masked = h_b.masked_fill(~valid.unsqueeze(-1), neg)
        z_max = h_masked.max(dim=1).values
        z_max = torch.where(has_any, z_max, torch.zeros_like(z_max))
        z_attn = torch.where(has_any, z_attn, torch.zeros_like(z_attn))
        return torch.cat([z_attn, z_max], dim=-1)

    def encode_stem(self, self_obs: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor) -> torch.Tensor:
        s = self.norm_self(self_obs)
        z = self.bullet_pool(s, bul_obs, bul_mask)
        joined = torch.cat([s, z], dim=-1)
        x = hnorm(self.in_scale.float() * self.in_fc(joined).float())
        for blk in self.stem:
            x = blk(x)
        return x

    def policy_trunk(self, h_stem: torch.Tensor) -> torch.Tensor:
        x = h_stem
        for blk in self.policy_tower:
            x = blk(x)
        return x

    def value_trunk(self, h_stem: torch.Tensor) -> torch.Tensor:
        x = h_stem
        for blk in self.value_tower:
            x = blk(x)
        return x

    def heads_value(self, h_val: torch.Tensor):
        return self.val_wdl(h_val).float(), self.val_legacy(h_val).float().squeeze(-1)

    def heads_aux(self, h_val: torch.Tensor):
        return (
            self.aux_death(h_val).float(),
            self.aux_opp_act(h_val).float(),
            self.aux_opp_delta(h_val).float(),
        )

    # ---------------------------------------------------------------- public forwards
    def forward(self, self_obs: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor):
        """Returns (logits[18], wdl_logits[3], legacy[], aux_death[8], aux_opp_act[18], aux_opp_delta[4])."""
        h = self.encode_stem(self_obs, bul_obs, bul_mask)
        h_pol = self.policy_trunk(h)
        h_val = self.value_trunk(h)
        logits = self.pol(h_pol).float()
        wdl, legacy = self.heads_value(h_val)
        a_d, a_o, a_x = self.heads_aux(h_val)
        return logits, wdl, legacy, a_d, a_o, a_x

    def forward_rollout(self, self_obs: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor):
        """Exported heads only: (logits, wdl_logits, legacy)."""
        h = self.encode_stem(self_obs, bul_obs, bul_mask)
        logits = self.pol(self.policy_trunk(h)).float()
        wdl, legacy = self.heads_value(self.value_trunk(h))
        return logits, wdl, legacy

    def forward_policy_only(self, self_obs: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor) -> torch.Tensor:
        return self.pol(self.policy_trunk(self.encode_stem(self_obs, bul_obs, bul_mask))).float()

    def forward_value_only(self, self_obs: torch.Tensor, bul_obs: torch.Tensor, bul_mask: torch.Tensor):
        """Returns (wdl_logits, legacy, h_val)."""
        h_val = self.value_trunk(self.encode_stem(self_obs, bul_obs, bul_mask))
        wdl, legacy = self.heads_value(h_val)
        return wdl, legacy, h_val

    @staticmethod
    def wdl_expected_value(wdl_logits: torch.Tensor, contempt_c: torch.Tensor | float = 0.0) -> torch.Tensor:
        p = F.softmax(wdl_logits.float(), dim=-1)
        return p[..., 0] - p[..., 2] - contempt_c * p[..., 1]

    # ---------------------------------------------------------------- V4NET004 I/O
    def _export_tensors(self) -> List[torch.Tensor]:
        ts: List[torch.Tensor] = [
            self.obs_mean, self.obs_inv_std,
            self.bul_fc1.weight, self.bul_fc1.bias, self.bul_fc2.weight, self.bul_fc2.bias,
            self.bul_q.weight, self.bul_q.bias, self.bul_k.weight, self.bul_k.bias,
            self.bul_v.weight, self.bul_v.bias, self.sink_k,
            self.in_fc.weight, self.in_fc.bias, self.in_scale,
        ]
        for blk in self.all_blocks():
            ts += [blk.fc1.weight, blk.fc1.bias, blk.s1, blk.fc2.weight, blk.fc2.bias, blk.alpha]
        ts += [
            self.pol.weight, self.pol.bias,
            self.val_wdl.weight, self.val_wdl.bias,
            self.val_legacy.weight, self.val_legacy.bias,
        ]
        return ts

    def _header(self, flags: int) -> Tuple[int, ...]:
        return (
            G4_SCHEMA_VERSION, G4_SELF_DIM, G4_MAX_BULLETS, G4_BULLET_DIM, G4_BULLET_HIDDEN,
            G4_ATTN_HEADS, G4_NUM_ACTIONS, self.hidden_dim, self.stem_blocks, self.policy_blocks,
            self.value_blocks, G4_WDL_DIM, self.act_kind, G4_QUANT_GROUP, int(flags), 0,
        )

    def export_v4net4_bin(self, path: Path | str, flags: int = 0) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = self._export_tensors()
        alpha_ids = {id(blk.alpha) for blk in self.all_blocks()}
        total = sum(t.numel() for t in tensors)
        cfg = (self.hidden_dim, self.stem_blocks, self.policy_blocks, self.value_blocks)
        exp = expected_param_count(*cfg)
        assert total == exp, f"V4NET004 param count {total} != formula {exp}"
        if cfg in EXPECTED_EXPORT_PARAMS:
            assert total == EXPECTED_EXPORT_PARAMS[cfg], f"V4NET004 {cfg}: {total} != {EXPECTED_EXPORT_PARAMS[cfg]}"
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(G4_NET_MAGIC)
            f.write(struct.pack("<16i", *self._header(flags)))
            for t in tensors:
                arr = t.detach().float()
                if id(t) in alpha_ids:
                    arr = arr.clamp(0.01, 0.99)
                f.write(arr.cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
        tmp.replace(path)
        assert path.stat().st_size == G4_HEADER_BYTES + 4 * total
        return total

    @staticmethod
    def read_v4net4_header(path: Path | str) -> Tuple[int, ...]:
        with Path(path).open("rb") as f:
            magic = f.read(8)
            if magic != G4_NET_MAGIC:
                raise ValueError(f"{path}: bad magic {magic!r}")
            return struct.unpack("<16i", f.read(64))

    @classmethod
    def from_v4net4_bin(cls, path: Path | str) -> "G4HydraSimBaNet":
        hdr = cls.read_v4net4_header(path)
        net = cls(hidden_dim=hdr[7], stem_blocks=hdr[8], policy_blocks=hdr[9], value_blocks=hdr[10], act_kind=hdr[12])
        net.load_v4net4_bin(path)
        return net

    @torch.no_grad()
    def load_v4net4_bin(self, path: Path | str) -> None:
        path = Path(path)
        hdr = self.read_v4net4_header(path)
        exp_hdr = self._header(hdr[14])
        if tuple(hdr) != exp_hdr:
            raise ValueError(f"{path}: header {hdr} != model {exp_hdr}")
        tensors = self._export_tensors()
        total = sum(t.numel() for t in tensors)
        data = np.fromfile(path, dtype="<f4", offset=G4_HEADER_BYTES)
        if data.size != total:
            raise ValueError(f"{path}: {data.size} floats != expected {total}")
        off = 0
        for t in tensors:
            n = t.numel()
            t.copy_(torch.from_numpy(data[off : off + n].copy()).view_as(t).to(t.dtype))
            off += n


class G4JointQHead(nn.Module):
    """Anti-symmetric low-rank bilinear 18x18 simultaneous-action Q-head on (h_val_0, h_val_1) (V4QMAT02)."""

    def __init__(self, hidden_dim: int = G4_DEFAULT_HIDDEN, num_actions: int = G4_NUM_ACTIONS, rank: int = 16) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.rank = rank
        self.u_proj = _ortho_init(nn.Linear(hidden_dim, num_actions * rank), gain=0.5)
        self.v_proj = _ortho_init(nn.Linear(hidden_dim, num_actions * rank), gain=0.5)
        self.b_own = _ortho_init(nn.Linear(hidden_dim, num_actions), gain=0.1)
        self.b_opp = _ortho_init(nn.Linear(hidden_dim, num_actions), gain=0.1)

    def _raw(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        B = h_a.shape[0]
        u = self.u_proj(h_a).view(B, self.num_actions, self.rank)
        v = self.v_proj(h_b).view(B, self.num_actions, self.rank)
        inter = torch.bmm(u, v.transpose(1, 2)) / math.sqrt(self.rank)
        return inter + self.b_own(h_a).unsqueeze(2) - self.b_opp(h_b).unsqueeze(1)

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        """Seat-0 payoff Q[i, j] with Q(h0, h1) == -Q(h1, h0)^T exactly."""
        return torch.tanh(0.5 * (self._raw(h0, h1) - self._raw(h1, h0).transpose(1, 2)))

    def export_v4qmat02(self, path: Path | str) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = [
            self.u_proj.weight, self.u_proj.bias, self.v_proj.weight, self.v_proj.bias,
            self.b_own.weight, self.b_own.bias, self.b_opp.weight, self.b_opp.bias,
        ]
        total = sum(t.numel() for t in tensors)
        with path.open("wb") as f:
            f.write(G4_QMAT_MAGIC)
            f.write(struct.pack("<4i", self.hidden_dim, self.num_actions, self.rank, 0))
            for t in tensors:
                f.write(t.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
        assert path.stat().st_size == 8 + 16 + 4 * total
        return total


def build_flagship(act_kind: int = 0) -> G4HydraSimBaNet:
    return G4HydraSimBaNet(512, 2, 2, 2, act_kind)


def build_fastroll(act_kind: int = 0) -> G4HydraSimBaNet:
    return G4HydraSimBaNet(256, 3, 0, 0, act_kind)
