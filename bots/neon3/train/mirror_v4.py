"""Gen 4 (Schema V4) exact algebraic left/right mirror map M (GEN4_ABI_SPEC.md §2-3).

Mirror convention: ``x_m[i] = SIGN[i] * x[PERM[i]]``.  Every table here is an exact involution
(``PERM[PERM[i]] == i`` and ``SIGN[i] * SIGN[PERM[i]] == +1``), so ``M(M(x)) == x`` bit-for-bit.

Provides:
- numpy tables ``PERM_SELF[272]``, ``SIGN_SELF[272]``, ``PERM_BUL[28]`` (identity), ``SIGN_BUL[28]``,
  ``PERM_ACT[18]``, ``PERM_MOV9[9]``, ``PERM_DODGE_ARC8[8]``, ``SIGN_OPP_DELTA[4]``;
- ``MirrorV4``: device-cached torch tensors with fast GPU gather+mul mirror ops;
- ``symmetrize_obs_stats``: exact mirror-equivariant frozen ObsNorm (``M(norm(s)) == norm(M(s))``);
- ``assert_mirror_tables()``: built-in involution checker.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

G4_SELF_DIM = 272
G4_MAX_BULLETS = 10
G4_BULLET_DIM = 28
G4_NUM_ACTIONS = 18

# ---------------------------------------------------------------------------------------------
# Action / move tables (§2)
# ---------------------------------------------------------------------------------------------
PERM_ACT = np.array([4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, 16, 17, 14, 15, 12, 13], dtype=np.int64)
PERM_MOV9 = np.array([2, 1, 0, 5, 4, 3, 8, 7, 6], dtype=np.int64)
PERM_DODGE_ARC8 = np.array([0, 1, 3, 2, 5, 4, 7, 6], dtype=np.int64)
# opp_pose_delta_6t = [dx_ego, dy_ego, dtheta, fired_6t]
SIGN_OPP_DELTA = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)

# Bullet token (§3): identity permutation, sign flips on lateral (ego-y) channels.
BUL_SIGN_FLIP_IDX = (1, 3, 17, 19, 21, 23, 25)
PERM_BUL = np.arange(G4_BULLET_DIM, dtype=np.int64)
SIGN_BUL = np.ones(G4_BULLET_DIM, dtype=np.float32)
SIGN_BUL[list(BUL_SIGN_FLIP_IDX)] = -1.0


def _build_self_tables() -> Tuple[np.ndarray, np.ndarray]:
    perm = np.arange(G4_SELF_DIM, dtype=np.int64)
    sign = np.ones(G4_SELF_DIM, dtype=np.float32)

    # Block 0 [0,14): lateral offset, lateral velocity, dtheta, last turn
    for i in (1, 3, 4, 10):
        sign[i] = -1.0
    # Block 1 [14,28)
    for i in (15, 18, 20, 23, 24):
        sign[i] = -1.0
    # Block 2 [28,54)
    for i in (31, 34, 36, 38, 49):
        sign[i] = -1.0
    # Block 3: own 16 rays [54..69] and opp 8 rays [70..77] (clockwise from nose)
    for r in range(16):
        perm[54 + r] = 54 + ((16 - r) % 16)
    for r in range(8):
        perm[70 + r] = 70 + ((8 - r) % 8)
    # Block 4: own 5x5 grid [78..102], opp 3x3 grid [103..111] (flip right index j)
    for i in range(5):
        for j in range(5):
            perm[78 + 5 * i + j] = 78 + 5 * i + (4 - j)
    for i in range(3):
        for j in range(3):
            perm[103 + 3 * i + j] = 103 + 3 * i + (2 - j)
    # Block 5: boundary right <-> left
    perm[114] = 115
    perm[115] = 114
    # Block 6: own close 6-angle triples [146..163], opp close 6-angle pairs [164..175]
    for k in range(6):
        for c in range(3):
            perm[146 + 3 * k + c] = 146 + 3 * (5 - k) + c
        for c in range(2):
            perm[164 + 2 * k + c] = 164 + 2 * (5 - k) + c
    # Own wide bank-shot summary L [176..180] <-> R [181..185], sin channels flip
    for c in range(5):
        perm[176 + c] = 181 + c
        perm[181 + c] = 176 + c
    sign[177] = -1.0
    sign[182] = -1.0
    # Opp wide bank-shot threat summary L [186..189] <-> R [190..193]
    for c in range(4):
        perm[186 + c] = 190 + c
        perm[190 + c] = 186 + c
    sign[187] = -1.0
    sign[191] = -1.0
    # Block 7: dodge_9 [194], dodge_arc_8 [203], threat_dodge_9 [211], fire_self_trap_9 [220], opp_dodge_9 [229]
    for base in (194, 211, 220, 229):
        for m in range(9):
            perm[base + m] = base + int(PERM_MOV9[m])
    for k in range(8):
        perm[203 + k] = 203 + int(PERM_DODGE_ARC8[k])
    # Block 8 [242,252): identity
    # Block 9: multi-scale history (k = 3, 7, 15), jerk & flips
    for off in (252, 257, 262):
        sign[off + 2] = -1.0  # opp_delta_ego.y
        sign[off + 3] = -1.0  # opp dtheta
    sign[267] = -1.0  # own_delta_7_ego.y
    sign[269] = -1.0  # opp_rot_accel
    return perm, sign


PERM_SELF, SIGN_SELF = _build_self_tables()


def _check_involution(perm: np.ndarray, sign: np.ndarray, name: str) -> None:
    n = perm.shape[0]
    assert sign.shape == (n,), f"{name}: sign shape {sign.shape} != ({n},)"
    assert np.array_equal(np.sort(perm), np.arange(n)), f"{name}: not a permutation"
    assert np.array_equal(perm[perm], np.arange(n)), f"{name}: permutation is not an involution"
    prod = sign * sign[perm]
    bad = np.flatnonzero(prod != 1.0)
    assert bad.size == 0, f"{name}: sign inconsistent at {bad.tolist()}"
    assert np.all(np.abs(sign) == 1.0), f"{name}: sign entries must be +-1"
    # Self-paired channels may carry either sign; a self-paired sign-flip channel must have zero mean.


def assert_mirror_tables() -> None:
    """Verify every permutation+sign map is an exact involution (M(M(x)) == x)."""
    _check_involution(PERM_SELF, SIGN_SELF, "SELF")
    _check_involution(PERM_BUL, SIGN_BUL, "BUL")
    _check_involution(PERM_ACT, np.ones(G4_NUM_ACTIONS, dtype=np.float32), "ACT")
    _check_involution(PERM_MOV9, np.ones(9, dtype=np.float32), "MOV9")
    _check_involution(PERM_DODGE_ARC8, np.ones(8, dtype=np.float32), "DODGE_ARC8")
    _check_involution(np.arange(4), SIGN_OPP_DELTA, "OPP_DELTA")
    # PERM_ACT must equal "turn -> -turn" on action = (thr+1)*6 + (turn+1)*2 + fire
    for a in range(G4_NUM_ACTIONS):
        thr, turn, fire = a // 6, (a % 6) // 2, a & 1
        assert PERM_ACT[a] == thr * 6 + (2 - turn) * 2 + fire, f"PERM_ACT[{a}] wrong"
    for m in range(9):
        assert PERM_ACT[2 * m] == 2 * PERM_MOV9[m], f"PERM_MOV9[{m}] inconsistent with PERM_ACT"
    # Spot-check spec rows
    assert SIGN_SELF.sum() == G4_SELF_DIM - 2 * int((SIGN_SELF < 0).sum())
    assert int((SIGN_SELF < 0).sum()) == 26, int((SIGN_SELF < 0).sum())
    assert set(np.flatnonzero(SIGN_BUL < 0).tolist()) == set(BUL_SIGN_FLIP_IDX)


# ---------------------------------------------------------------------------------------------
# numpy mirror helpers
# ---------------------------------------------------------------------------------------------
def mirror_self_np(x: np.ndarray) -> np.ndarray:
    return x[..., PERM_SELF] * SIGN_SELF.astype(x.dtype, copy=False)


def mirror_bul_np(x: np.ndarray) -> np.ndarray:
    return x * SIGN_BUL.astype(x.dtype, copy=False)


def mirror_actions_np(a: np.ndarray) -> np.ndarray:
    return PERM_ACT[a]


def mirror_logits_np(logits: np.ndarray) -> np.ndarray:
    return logits[..., PERM_ACT]


def mirror_opp_delta_np(d: np.ndarray) -> np.ndarray:
    return d * SIGN_OPP_DELTA.astype(d.dtype, copy=False)


# ---------------------------------------------------------------------------------------------
# Exact mirror-symmetric frozen ObsNorm
# ---------------------------------------------------------------------------------------------
STD_FLOOR = 0.1  # => inv_std <= 10.0


def data_driven_norm_mask(vmin: np.ndarray, vmax: np.ndarray, is_binary: np.ndarray) -> np.ndarray:
    """Normalize only continuous signed / wide channels.

    Leaves untouched (mean=0, inv_std=1): binary flags & masks (values observed only in {0, 1}) and every
    channel observed inside [0, 1] (survival probabilities, fractions, bounded distances).  The result is
    closed under the mirror permutation (a channel and its mirror partner are both normalized or neither).
    """
    vmin = np.asarray(vmin, dtype=np.float64)
    vmax = np.asarray(vmax, dtype=np.float64)
    is_binary = np.asarray(is_binary, dtype=bool)
    unit_bounded = (vmin >= -1e-6) & (vmax <= 1.0 + 1e-6)
    mask = (~is_binary) & (~unit_bounded)
    return mask | mask[PERM_SELF]


def symmetrize_obs_stats(
    mean_np: np.ndarray, var_np: np.ndarray, norm_mask_np: np.ndarray, std_floor: float = STD_FLOOR
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact mirror-symmetric ``(obs_mean[272], obs_inv_std[272])`` (float32).

    Stats are those of the mirror-augmented distribution (s and M(s) with equal weight):
        mu_i  = 0.5 * (m_i + SIGN_i * m_P(i))
        E2_i  = 0.5 * ((v_i + m_i^2) + (v_P(i) + m_P(i)^2)),  var_i = E2_i - mu_i^2
    Values are computed once per mirror orbit and assigned to the partner as ``mu_P(i) = SIGN_i * mu_i`` and
    ``inv_std_P(i) = inv_std_i``, so ``M(norm(s)) == norm(M(s))`` holds bit-exactly in float32.
    Self-paired sign-flipped channels get ``mu = 0`` exactly.  Unmasked channels: mean 0, inv_std 1.
    """
    m = np.asarray(mean_np, dtype=np.float64).reshape(G4_SELF_DIM)
    v = np.maximum(np.asarray(var_np, dtype=np.float64).reshape(G4_SELF_DIM), 0.0)
    mask = np.asarray(norm_mask_np, dtype=bool).reshape(G4_SELF_DIM)
    mask = mask | mask[PERM_SELF]
    sign = SIGN_SELF.astype(np.float64)

    out_mean = np.zeros(G4_SELF_DIM, dtype=np.float32)
    out_inv = np.ones(G4_SELF_DIM, dtype=np.float32)
    for i in range(G4_SELF_DIM):
        j = int(PERM_SELF[i])
        if j < i or not mask[i]:
            continue
        mu = 0.5 * (m[i] + sign[i] * m[j])
        if j == i and sign[i] < 0:
            mu = 0.0
        e2 = 0.5 * ((v[i] + m[i] * m[i]) + (v[j] + m[j] * m[j]))
        var = max(e2 - mu * mu, 0.0)
        std = max(float(np.sqrt(var)), std_floor)
        mu32 = np.float32(mu)
        inv32 = np.float32(1.0 / std)
        out_mean[i] = mu32
        out_inv[i] = inv32
        if j != i:
            out_mean[j] = np.float32(SIGN_SELF[i]) * mu32  # exact negation / copy in float32
            out_inv[j] = inv32
    assert np.all(out_inv <= np.float32(1.0 / std_floor) + 1e-6)
    return out_mean, out_inv


def check_obs_norm_equivariance(obs_mean: np.ndarray, obs_inv_std: np.ndarray, samples: np.ndarray) -> float:
    """max |M(norm(s)) - norm(M(s))| in float32 (should be exactly 0.0)."""
    s = np.asarray(samples, dtype=np.float32)
    mu = np.asarray(obs_mean, dtype=np.float32)
    k = np.asarray(obs_inv_std, dtype=np.float32)
    a = mirror_self_np((s - mu) * k)
    b = (mirror_self_np(s) - mu) * k
    return float(np.max(np.abs(a - b))) if s.size else 0.0


# ---------------------------------------------------------------------------------------------
# torch device-cached mirror module
# ---------------------------------------------------------------------------------------------
try:
    import torch

    class MirrorV4:
        """Device-cached mirror tables with fast gather+mul ops (zero CPU work)."""

        def __init__(self, device: "torch.device | str" = "cpu") -> None:
            self.device = torch.device(device)
            self.perm_self = torch.as_tensor(PERM_SELF, dtype=torch.long, device=self.device)
            self.sign_self = torch.as_tensor(SIGN_SELF, dtype=torch.float32, device=self.device)
            self.sign_bul = torch.as_tensor(SIGN_BUL, dtype=torch.float32, device=self.device)
            self.perm_act = torch.as_tensor(PERM_ACT, dtype=torch.long, device=self.device)
            self.perm_mov9 = torch.as_tensor(PERM_MOV9, dtype=torch.long, device=self.device)
            self.sign_opp_delta = torch.as_tensor(SIGN_OPP_DELTA, dtype=torch.float32, device=self.device)
            self._cache: dict = {}

        def _sign(self, base: "torch.Tensor", ref: "torch.Tensor") -> "torch.Tensor":
            if ref.dtype == base.dtype:
                return base
            key = (id(base), ref.dtype)
            t = self._cache.get(key)
            if t is None:
                t = base.to(ref.dtype)
                self._cache[key] = t
            return t

        def mirror_self(self, self_obs: "torch.Tensor") -> "torch.Tensor":
            return self_obs.index_select(-1, self.perm_self) * self._sign(self.sign_self, self_obs)

        def mirror_bul(self, bul_obs: "torch.Tensor") -> "torch.Tensor":
            return bul_obs * self._sign(self.sign_bul, bul_obs)

        def mirror_obs(self, self_obs: "torch.Tensor", bul_obs: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            return self.mirror_self(self_obs), self.mirror_bul(bul_obs)

        def mirror_actions(self, actions: "torch.Tensor") -> "torch.Tensor":
            return self.perm_act[actions.long()]

        def mirror_logits(self, logits: "torch.Tensor") -> "torch.Tensor":
            return logits.index_select(-1, self.perm_act)

        def mirror_move9(self, x9: "torch.Tensor") -> "torch.Tensor":
            return x9.index_select(-1, self.perm_mov9)

        def mirror_opp_delta(self, delta: "torch.Tensor") -> "torch.Tensor":
            return delta * self._sign(self.sign_opp_delta, delta)

        @staticmethod
        def symmetrize_obs_stats(mean_np, var_np, norm_mask_np, std_floor: float = STD_FLOOR):
            return symmetrize_obs_stats(mean_np, var_np, norm_mask_np, std_floor)

        @staticmethod
        def assert_tables() -> None:
            assert_mirror_tables()

except ImportError:  # pragma: no cover - numpy-only environments
    MirrorV4 = None  # type: ignore


assert_mirror_tables()
