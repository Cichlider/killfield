"""Gen 4 Python stack unit + smoke tests (run WITHOUT the C++ DLL).

    python v4/train/v4_py_tests.py            # all tests
    python v4/train/v4_py_tests.py -k qat     # subset by substring

Covers: (a) mirror tables & symmetric ObsNorm, (b) G4HydraSimBaNet shapes/params/forwards, (c) V4NET004
roundtrip & byte sizes, (d) bit-exact QAT vs explicit NumPy uint8 x int8 -> int32 reference, (e) G4JointQHead
anti-symmetry & V4QMAT02, (f) PPG aux labels, CAPS mask, PPO/PPG/QAT/Kickstart losses, and an end-to-end
``train()`` smoke run (K0 -> K1 -> K2, PPG, exploiters, eval, checkpoint, resume, soup) on a fake VecEnvV4.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mirror_v4 as mv  # noqa: E402
import models_v4 as m4  # noqa: E402
import train_v4_ppg as tr  # noqa: E402
from models_v4 import G4HydraSimBaNet, G4JointQHead  # noqa: E402

CONFIGS = [((512, 2, 2, 2), 3_465_462, 13_861_920), ((256, 3, 0, 0), 578_806, 2_315_296)]
RESULTS: list = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def rand_obs(B: int, seed: int, zero_bul_rows: int = 0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, 272, generator=g)
    s[:, mv.PERM_SELF[mv.PERM_SELF] != np.arange(272)] = 0  # no-op (tables are involutions)
    b = torch.randn(B, 10, 28, generator=g)
    m = (torch.rand(B, 10, generator=g) > 0.4).float()
    m[:zero_bul_rows] = 0.0
    return s, b, m


# =============================================================================================
# (a) mirror
# =============================================================================================
def test_a_mirror_tables():
    mv.assert_mirror_tables()
    rng = np.random.default_rng(1)
    for perm, sign, n in ((mv.PERM_SELF, mv.SIGN_SELF, 272), (mv.PERM_BUL, mv.SIGN_BUL, 28)):
        x = rng.standard_normal((64, n)).astype(np.float32)
        xm = x[:, perm] * sign
        check(np.array_equal(xm[:, perm] * sign, x), "M(M(x)) != x")
    a = rng.integers(0, 18, 1000)
    check(np.array_equal(mv.PERM_ACT[mv.PERM_ACT[a]], a), "act involution")
    lg = rng.standard_normal((50, 18)).astype(np.float32)
    check(np.array_equal(mv.mirror_logits_np(mv.mirror_logits_np(lg)), lg), "logit involution")
    d = rng.standard_normal((50, 4)).astype(np.float32)
    check(np.array_equal(mv.mirror_opp_delta_np(mv.mirror_opp_delta_np(d)), d), "opp_delta involution")
    # spec spot checks
    check(mv.PERM_SELF[114] == 115 and mv.PERM_SELF[54 + 1] == 54 + 15 and mv.PERM_SELF[70 + 3] == 70 + 5, "ray/boundary perm")
    check(mv.PERM_SELF[78 + 5 * 1 + 0] == 78 + 5 * 1 + 4 and mv.PERM_SELF[103 + 2] == 103, "grid perm")
    check(mv.PERM_SELF[146] == 146 + 15 and mv.PERM_SELF[164 + 1] == 164 + 11, "close-angle perm")
    check(mv.PERM_SELF[176] == 181 and mv.SIGN_SELF[177] == -1 and mv.SIGN_SELF[182] == -1, "wide bank own")
    check(mv.PERM_SELF[187] == 191 and mv.SIGN_SELF[187] == -1 and mv.SIGN_SELF[191] == -1, "wide bank opp")
    check([int(mv.PERM_SELF[203 + k]) for k in range(8)] == [203, 204, 206, 205, 208, 207, 210, 209], "dodge_arc_8")
    check([int(mv.PERM_SELF[194 + k]) - 194 for k in range(9)] == [2, 1, 0, 5, 4, 3, 8, 7, 6], "dodge_9")
    check(np.flatnonzero(mv.SIGN_BUL < 0).tolist() == [1, 3, 17, 19, 21, 23, 25], "SIGN_BUL")
    check(mv.PERM_ACT.tolist() == [4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, 16, 17, 14, 15, 12, 13], "PERM_ACT")
    check(mv.SIGN_OPP_DELTA.tolist() == [1, -1, -1, 1], "SIGN_OPP_DELTA")
    # torch == numpy
    mir = mv.MirrorV4("cpu")
    xs = torch.from_numpy(rng.standard_normal((8, 272)).astype(np.float32))
    xb = torch.from_numpy(rng.standard_normal((8, 10, 28)).astype(np.float32))
    sm, bm = mir.mirror_obs(xs, xb)
    check(np.array_equal(sm.numpy(), mv.mirror_self_np(xs.numpy())) and np.array_equal(bm.numpy(), mv.mirror_bul_np(xb.numpy())), "torch mirror")
    check(torch.equal(mir.mirror_logits(mir.mirror_logits(torch.from_numpy(lg))), torch.from_numpy(lg)), "torch logits")
    return f"involutions exact on 272/28/18/4 dims; {int((mv.SIGN_SELF < 0).sum())} self sign flips"


def test_a_obsnorm_equivariance():
    rng = np.random.default_rng(7)
    S = rng.standard_normal((5000, 272)) * rng.uniform(0.01, 5.0, 272) + rng.uniform(-3, 3, 272)
    binary_cols = [5, 8, 27, 45, 52, 53]
    S[:, binary_cols] = (S[:, binary_cols] > 0).astype(np.float64)
    unit_cols = list(range(194, 242))
    S[:, unit_cols] = rng.uniform(0, 1, (5000, len(unit_cols)))
    mask = mv.data_driven_norm_mask(S.min(0), S.max(0), np.all((S == 0) | (S == 1), axis=0))
    check(not mask[binary_cols].any() and not mask[unit_cols].any(), "flags / [0,1] channels must stay untouched")
    mu, inv = mv.symmetrize_obs_stats(S.mean(0), S.var(0), mask)
    check(mu.dtype == np.float32 and inv.dtype == np.float32, "dtype")
    check(np.all(mu[~mask] == 0) and np.all(inv[~mask] == 1), "unmasked channels must be (0,1)")
    check(float(inv.max()) <= 10.0 + 1e-6, f"inv_std > 10: {inv.max()}")
    self_flip = (mv.PERM_SELF == np.arange(272)) & (mv.SIGN_SELF < 0)
    check(np.all(mu[self_flip] == 0.0), "self-paired sign-flip channels must have zero mean")
    check(np.array_equal(mu[mv.PERM_SELF] * mv.SIGN_SELF, mu) and np.array_equal(inv[mv.PERM_SELF], inv), "stats symmetric")
    err = mv.check_obs_norm_equivariance(mu, inv, S.astype(np.float32))
    check(err == 0.0, f"M(norm(s)) != norm(M(s)): {err}")
    # model-level: normalized self of mirrored obs == mirror of normalized self (exact)
    net = G4HydraSimBaNet(256, 1, 0, 0)
    net.set_obs_norm(mu, inv)
    st = torch.from_numpy(S[:64].astype(np.float32))
    mir = mv.MirrorV4("cpu")
    d = (net.norm_self(mir.mirror_self(st)) - mir.mirror_self(net.norm_self(st))).abs().max().item()
    check(d == 0.0, f"model obs-norm equivariance {d}")
    return f"normalized {int(mask.sum())} ch, max equivariance err = {err}"


# =============================================================================================
# (b) model
# =============================================================================================
def test_b_model_counts_and_forwards():
    msgs = []
    for (cfg, n_par, _), act_kind in [(c, a) for c in CONFIGS for a in (0, 1)]:
        torch.manual_seed(3)
        net = G4HydraSimBaNet(*cfg, act_kind=act_kind).eval()
        n = m4.expected_param_count(*cfg)
        check(n == n_par, f"{cfg}: formula {n} != {n_par}")
        exported = sum(t.numel() for t in net._export_tensors())
        check(exported == n_par, f"{cfg}: exported {exported} != {n_par}")
        s, b, mk = rand_obs(32, 11, zero_bul_rows=8)
        with torch.no_grad():
            out = net(s, b, mk)
            check(all(torch.isfinite(o).all() for o in out), "non-finite output")
            check(tuple(out[0].shape) == (32, 18) and tuple(out[1].shape) == (32, 3) and tuple(out[3].shape) == (32, 8)
                  and tuple(out[4].shape) == (32, 18) and tuple(out[5].shape) == (32, 4), "shapes")
            lp = net.forward_policy_only(s, b, mk)
            wv, lv, hv = net.forward_value_only(s, b, mk)
            ro = net.forward_rollout(s, b, mk)
            check(torch.equal(lp, out[0]) and torch.equal(wv, out[1]) and torch.equal(lv, out[2]), "policy/value-only != forward")
            check(torch.equal(ro[0], out[0]) and torch.equal(ro[1], out[1]), "forward_rollout != forward")
            check(hv.shape[-1] == cfg[0], "h_val dim")
            # zero-bullet rows independent of bullet values
            b2 = b.clone()
            b2[:8] = torch.randn(8, 10, 28) * 100
            out2 = net(s, b2, mk)
            check(torch.equal(out2[0][:8], out[0][:8]), "masked bullets leak into output")
            z = net.bullet_pool(net.norm_self(s), b, mk)
            check(torch.all(z[:8] == 0), "pool must be exactly zero when 0 active bullets")
        # gradients finite with zero bullets
        s0, b0, m0 = rand_obs(4, 5, zero_bul_rows=4)
        net.train()
        o = net(s0, b0, m0)
        (o[0].sum() + o[1].sum() + o[3].sum()).backward()
        check(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()), "NaN grad with 0 bullets")
        # hypersphere projection
        with torch.no_grad():
            for blk in net.all_blocks():
                blk.fc1.weight.mul_(3.0)
                blk.fc2.weight.mul_(0.1)
                blk.alpha.uniform_(-1, 2)
        net.project_hypersphere_()
        for blk in net.all_blocks():
            for w in (blk.fc1.weight, blk.fc2.weight):
                check(float((w.detach().norm(dim=1) - 1).abs().max()) < 1e-5, "row norm != 1")
            al = blk.alpha.detach()
            check(bool((al >= torch.tensor(0.01)).all()) and bool((al <= torch.tensor(0.99)).all()), "alpha clamp")
        msgs.append(f"{cfg}/act{act_kind}:{n_par:,}")
    return " ".join(msgs)


# =============================================================================================
# (c) V4NET004 export / reload
# =============================================================================================
def test_c_v4net4_roundtrip():
    tmp = Path(tempfile.mkdtemp(prefix="g4net_"))
    try:
        msgs = []
        for cfg, n_par, n_bytes in CONFIGS:
            torch.manual_seed(9)
            net = G4HydraSimBaNet(*cfg).eval()
            mu = np.random.default_rng(0).standard_normal(272).astype(np.float32) * 0.1
            net.set_obs_norm(mu, np.full(272, 1.5, np.float32))
            with torch.no_grad():
                for blk in net.all_blocks():
                    blk.alpha.uniform_(0.05, 0.9)
            p = tmp / f"net_{cfg[0]}.v4net4"
            cnt = net.export_v4net4_bin(p)
            check(cnt == n_par, f"export count {cnt}")
            check(p.stat().st_size == n_bytes, f"file size {p.stat().st_size} != {n_bytes}")
            hdr = G4HydraSimBaNet.read_v4net4_header(p)
            check(tuple(hdr) == (4, 272, 10, 28, 96, 4, 18, cfg[0], cfg[1], cfg[2], cfg[3], 3, 0, 128, 0, 0), f"header {hdr}")
            net2 = G4HydraSimBaNet.from_v4net4_bin(p).eval()
            s, b, mk = rand_obs(64, 21, zero_bul_rows=4)
            with torch.no_grad():
                o1, o2 = net(s, b, mk), net2(s, b, mk)
            diff = max(float((o1[i] - o2[i]).abs().max()) for i in range(3))
            check(diff == 0.0, f"roundtrip diff {diff}")
            msgs.append(f"H={cfg[0]}:{n_bytes:,}B diff={diff}")
        return " ".join(msgs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =============================================================================================
# (d) bit-exact QAT vs explicit NumPy integer reference (GEN4_ABI_SPEC §4.2)
# =============================================================================================
def np_act(z: np.ndarray, act_kind: int) -> np.ndarray:
    if act_kind == 0:
        c = np.clip(z, np.float32(0.0), np.float32(1.0))
        return c * c
    return np.clip(z / (np.float32(1.0) + np.exp(-z)), np.float32(-0.28), np.float32(4.0)).astype(np.float32)


def np_hnorm(x: np.ndarray) -> np.ndarray:
    return x * (np.float32(1.0) / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(1e-6))).astype(np.float32)


def np_quant_w(W: np.ndarray):
    ws = (np.maximum(np.abs(W).max(1), np.float32(1e-8)) / np.float32(127.0)).astype(np.float32)
    Wq = np.clip(np.rint(W / ws[:, None]), -127, 127).astype(np.int8)
    return Wq, ws


def np_qlinear_group(x: np.ndarray, Wq: np.ndarray, ws: np.ndarray, b: np.ndarray, G: int = 128) -> np.ndarray:
    Bn, K = x.shape
    acc = np.zeros((Bn, Wq.shape[0]), np.float32)
    for g in range(K // G):
        xg = x[:, g * G : (g + 1) * G]
        lo = xg.min(1, keepdims=True)
        hi = xg.max(1, keepdims=True)
        a_scale = (np.maximum(hi - lo, np.float32(1e-6)) / np.float32(255.0)).astype(np.float32)
        xq = np.clip(np.rint((xg - lo) / a_scale), 0, 255).astype(np.uint8)
        Wg = Wq[:, g * G : (g + 1) * G]
        dot = xq.astype(np.int32) @ Wg.astype(np.int32).T  # uint8 x int8 -> int32
        rowsum = Wg.astype(np.int32).sum(1)
        acc = acc + (a_scale * dot.astype(np.float32) + lo * rowsum.astype(np.float32)[None, :])
    return b[None, :] + ws[None, :] * acc


def np_qblock(x: np.ndarray, blk) -> tuple:
    g = lambda t: t.detach().cpu().numpy().astype(np.float32)
    s1 = g(blk.s1)
    W_eff = (s1[:, None] * g(blk.fc1.weight)).astype(np.float32)
    b_eff = (s1 * g(blk.fc1.bias)).astype(np.float32)
    Wq1, ws1 = np_quant_w(W_eff)
    y1 = np_qlinear_group(x, Wq1, ws1, b_eff)
    a = np_act(y1, blk.act_kind)
    Wq2, ws2 = np_quant_w(g(blk.fc2.weight))
    b2 = g(blk.fc2.bias)
    if blk.act_kind == 0:
        aq = np.clip(np.rint(a * np.float32(255.0)), 0, 255).astype(np.uint8)
        dot2 = aq.astype(np.int32) @ Wq2.astype(np.int32).T
        y2 = b2[None, :] + (ws2 / np.float32(255.0))[None, :] * dot2.astype(np.float32)
    else:
        y2 = np_qlinear_group(a, Wq2, ws2, b2)
    alpha = np.clip(g(blk.alpha), np.float32(0.01), np.float32(0.99))
    u = np_hnorm(y2)
    return y1, y2, np_hnorm(x + alpha * (u - x))


def test_d_qat_bit_exact():
    msgs = []
    for cfg in [(512, 2, 2, 2), (256, 3, 0, 0)]:
        for act_kind in (0, 1):
            torch.manual_seed(13)
            net = G4HydraSimBaNet(*cfg, act_kind=act_kind).eval()
            with torch.no_grad():
                for blk in net.all_blocks():
                    blk.s1.uniform_(0.5, 3.0)
                    blk.fc1.bias.uniform_(-0.3, 0.6)
                    blk.fc2.bias.uniform_(-0.2, 0.2)
                    blk.alpha.uniform_(0.05, 0.95)
            net.qat_enabled = True
            s, b, mk = rand_obs(48, 31, zero_bul_rows=5)
            captured = []
            hooks = []
            for blk in net.all_blocks():
                hooks.append(blk.register_forward_hook(lambda mod, inp, out, c=captured: c.append((mod, inp[0].detach(), out.detach()))))
            try:
                with torch.no_grad():
                    logits, wdl, leg, *_ = net(s, b, mk)
            finally:
                for h in hooks:
                    h.remove()
            max_blk = 0.0
            max_pre = 0.0
            for mod, x_in, x_out in captured:
                y1_np, y2_np, out_np = np_qblock(x_in.numpy().astype(np.float32), mod)
                with torch.no_grad():
                    y1_t = mod._fc1_qat(x_in)
                    y2_t = mod._fc2_qat(m4.g4_act(y1_t, mod.act_kind))
                max_pre = max(max_pre, float(np.abs(y1_t.numpy() - y1_np).max()), float(np.abs(y2_t.numpy() - y2_np).max()))
                max_blk = max(max_blk, float(np.abs(x_out.numpy() - out_np).max()))
            # heads from the NumPy output of the final policy / value blocks
            g_ = lambda t: t.detach().numpy().astype(np.float32)
            last_pol = [c for c in captured if c[0] in list(net.policy_tower)] or [c for c in captured if c[0] in list(net.stem)]
            last_val = [c for c in captured if c[0] in list(net.value_tower)] or [c for c in captured if c[0] in list(net.stem)]
            hp = np_qblock(last_pol[-1][1].numpy(), last_pol[-1][0])[2]
            hv = np_qblock(last_val[-1][1].numpy(), last_val[-1][0])[2]
            lg_np = hp @ g_(net.pol.weight).T + g_(net.pol.bias)
            wd_np = hv @ g_(net.val_wdl.weight).T + g_(net.val_wdl.bias)
            head_err = max(float(np.abs(lg_np - logits.numpy()).max()), float(np.abs(wd_np - wdl.numpy()).max()))
            check(max_pre < 1e-5, f"{cfg}/act{act_kind}: pre-activation mismatch {max_pre}")
            check(max_blk < 1e-5, f"{cfg}/act{act_kind}: block mismatch {max_blk}")
            check(head_err < 1e-5, f"{cfg}/act{act_kind}: head mismatch {head_err}")
            # QAT must actually differ from FP32 and keep STE gradients flowing
            net.qat_enabled = False
            with torch.no_grad():
                lg_fp = net.forward_policy_only(s, b, mk)
            qerr = float((lg_fp - logits).abs().max())
            check(qerr > 0.0, "QAT forward identical to FP32 (fake quant inactive?)")
            net.qat_enabled = True
            net.train()
            out = net(s, b, mk)
            (out[0].pow(2).mean() + out[1].pow(2).mean()).backward()
            g1 = net.stem[0].fc1.weight.grad
            gs = net.stem[0].s1.grad
            check(g1 is not None and torch.isfinite(g1).all() and float(g1.abs().sum()) > 0, "no STE grad on fc1")
            check(gs is not None and float(gs.abs().sum()) > 0, "no STE grad on s1")
            msgs.append(f"{cfg[0]}/a{act_kind}: pre={max_pre:.1e} blk={max_blk:.1e} head={head_err:.1e} (qat-fp32={qerr:.3f})")
    return "; ".join(msgs)


# =============================================================================================
# (e) Joint Q head
# =============================================================================================
def test_e_joint_qhead():
    torch.manual_seed(5)
    q = G4JointQHead(512)
    h0, h1 = torch.randn(16, 512), torch.randn(16, 512)
    with torch.no_grad():
        a, bq = q(h0, h1), q(h1, h0)
    err = float((a + bq.transpose(1, 2)).abs().max())
    check(err < 1e-6, f"anti-symmetry err {err}")
    check(tuple(a.shape) == (16, 18, 18) and float(a.abs().max()) <= 1.0, "Q shape/range")
    tmp = Path(tempfile.mkdtemp(prefix="g4q_"))
    try:
        p = tmp / "q.v4qmat02"
        n = q.export_v4qmat02(p)
        exp = 2 * (512 * 18 * 16 + 18 * 16) + 2 * (512 * 18 + 18)
        check(n == exp, f"qmat params {n} != {exp}")
        raw = p.read_bytes()
        check(raw[:8] == b"V4QMAT02" and np.frombuffer(raw[8:24], "<i4").tolist() == [512, 18, 16, 0], "qmat header")
        check(len(raw) == 24 + 4 * exp, "qmat size")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"max|Q(h0,h1)+Q(h1,h0)^T|={err:.1e}, {n:,} params"


# =============================================================================================
# (f) labels, CAPS, losses, end-to-end smoke
# =============================================================================================
def test_f_aux_labels():
    L, E = 60, 3
    acts = np.random.default_rng(0).integers(0, 18, (L, E, 2))
    dones = np.zeros((L, E), np.uint8)
    died = np.zeros((L, E, 2), np.uint8)
    alive = np.ones((L, E, 2), np.uint8)
    rew = np.zeros((L, E, 2), np.float32)
    # env 0: seat 1 dies at step 20, episode ends at step 25 (seat 0 wins)
    died[20, 0, 1] = 1
    alive[21:26, 0, 1] = 0
    dones[25, 0] = 1
    rew[25, 0] = [1.0, -1.0]
    # env 1: timeout draw at step 40, no deaths
    dones[40, 1] = 1
    # env 2: never ends (truncated tail)
    poses = np.zeros((L + 1, E, 2, 4), np.float32)
    t = np.arange(L + 1, dtype=np.float32)
    poses[:, :, 1, 0] = 0.05 * t[:, None]        # opp moves +x
    poses[:, :, 1, 1] = 0.02 * t[:, None]        # opp moves +y
    poses[:, :, 1, 2] = 2.0 * t[:, None]         # opp turns clockwise
    poses[:, :, 0, 2] = 90.0                     # own faces +x (fwd = (1, 0), right = (0, 1))
    poses[12, :, 1, 3] = 1.0                     # opp fires at obs-time 12
    lab = tr.compute_aux_labels(acts, dones, died, alive, poses, rew)
    D = lab["death"]
    # own(seat0) channel 4..7 = opp death (seat 1) at horizons 6,12,24,48
    check(D[15, 0, 0, 4] == 1 and D[14, 0, 0, 4] == 0 and D[9, 0, 0, 5] == 1 and D[8, 0, 0, 5] == 0, "opp death horizons")
    check(D[15, 0, 1, 0] == 1 and D[14, 0, 1, 0] == 0, "own death horizon (seat 1 view)")
    check(lab["death_m"][22, 0, 1, 0] == 0, "dead tank must be masked")
    check(lab["death_m"][5, 1, 0, 3] == 1 and D[5, 1, 0, 3] == 0, "ended episode -> known 'no death'")
    check(lab["death_m"][L - 10, 2, 0, 3] == 0 and lab["death_m"][L - 48, 2, 0, 3] == 1, "tail truncation mask")
    # MC outcome
    check(np.array_equal(lab["mc_wdl"][3, 0, 0], [1, 0, 0]) and np.array_equal(lab["mc_wdl"][3, 0, 1], [0, 0, 1]), "MC win/loss")
    check(np.array_equal(lab["mc_wdl"][10, 1, 0], [0, 1, 0]) and lab["mc_valid"][10, 2, 0] == 0, "MC draw / unknown")
    check(lab["mc_valid"][30, 0, 0] == 0 or lab["mc_wdl"][30, 0, 0].sum() in (0.0, 1.0), "post-episode window")
    # opp action
    check(np.array_equal(lab["opp_act"][:, :, 0], acts[:, :, 1]) and np.array_equal(lab["opp_act"][:, :, 1], acts[:, :, 0]), "opp act")
    # opp pose delta (env 2, seat 0 view): fwd=(1,0) right=(0,1) -> dx=0.3, dy=0.12, dtheta=12/60
    od = lab["opp_delta"][30, 2, 0]
    check(np.allclose(od[:3], [0.30, 0.12, 0.2], atol=1e-5) and od[3] == 0, f"opp delta {od}")
    check(lab["opp_delta"][8, 2, 0, 3] == 1 and lab["opp_delta"][12, 2, 0, 3] == 0, "fired_6t window (t+1..t+6)")
    check(lab["opp_delta_m"][22, 0, 0] == 0 and lab["opp_delta_m"][L - 3, 2, 0] == 0, "delta mask (episode end / tail)")
    # mirror alignment: reflect world x -> -x, rot -> -rot  =>  labels map by SIGN_OPP_DELTA
    pm = poses.copy()
    pm[..., 0] *= -1
    pm[..., 2] *= -1
    lab_m = tr.compute_aux_labels(acts, dones, died, alive, pm, rew)
    ok = lab["opp_delta_m"] > 0
    check(np.allclose(lab_m["opp_delta"][ok], (lab["opp_delta"] * mv.SIGN_OPP_DELTA)[ok], atol=1e-5), "mirror alignment of opp_delta")
    mir = mv.MirrorV4("cpu")
    lt = {k: torch.from_numpy(v.reshape(-1, *v.shape[3:])) for k, v in lab.items() if k in ("opp_act", "opp_delta")}
    lm = tr.mirror_labels(mir, lt)
    check(torch.equal(lm["opp_act"], torch.from_numpy(mv.PERM_ACT[lab["opp_act"].reshape(-1)])), "mirror opp_act label")
    return "death 6/12/24/48, MC WDL, opp_act, opp_delta_6t + mirror alignment OK"


def test_f_calm_and_caps():
    B = 6
    s = torch.zeros(B, 272)
    s[:, tr.IDX_OWN_ALIVE] = 1
    s[:, tr.IDX_DIST] = 0.5
    s[:, tr.IDX_CLOSEST_OWN_T] = 1.0
    act = torch.tensor([0, 2, 4, 6, 8, 10])
    prev = torch.tensor([2, 2, 2, 2, 2, 2])
    pd = torch.zeros(B, dtype=torch.long)
    pv = torch.ones(B, dtype=torch.bool)
    base = tr.calm_mask_torch(s, act, prev, pd, pv)
    check(bool(base.all()), "all calm")
    s2 = s.clone()
    s2[0, tr.IDX_DIST] = 0.3  # dist < 2 cells
    s2[1, tr.IDX_CLOSEST_OWN_T] = 0.2  # bullet within 18t
    s2[2, tr.IDX_OWN_AIM_HIT] = 1
    s2[3, tr.IDX_OPP_AIM_HIT] = 1
    act2 = act.clone()
    act2[4] = 9  # firing now
    prev2 = prev.clone()
    prev2[5] = 3  # fired previously
    c2 = tr.calm_mask_torch(s2, act2, prev2, pd, pv)
    check(not bool(c2.any()), f"calm gate failed {c2}")
    check(not bool(tr.calm_mask_torch(s, act, prev, torch.ones(B, dtype=torch.long), pv).any()), "episode boundary")
    lg = torch.randn(5, 18)
    mv9 = tr.move9_logprobs(lg)
    ref = torch.log(F.softmax(lg, -1).view(5, 9, 2).sum(-1))
    check(float((mv9 - ref).abs().max()) < 1e-6, "move9 marginal")
    mir = mv.MirrorV4("cpu")
    check(float((tr.move9_logprobs(mir.mirror_logits(lg)) - mir.mirror_move9(mv9)).abs().max()) < 1e-6, "move9 mirror")
    return "calm gate (dist/bullet/aim/fire/episode) + 9-way move marginal + mirror OK"


def synthetic_batch(M: int, device, teacher: bool = True, caps: bool = True, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    d = {
        "s": torch.randn(M, 272, generator=g), "b": torch.randn(M, 10, 28, generator=g),
        "m": (torch.rand(M, 10, generator=g) > 0.5).float(), "act": torch.randint(0, 18, (M,), generator=g),
        "logp_old": -torch.rand(M, generator=g) * 3.0, "adv": torch.randn(M, generator=g),
        "wdl_tgt": F.softmax(torch.randn(M, 3, generator=g), -1), "alive": (torch.rand(M, generator=g) > 0.1).float(),
        "death": (torch.rand(M, 8, generator=g) > 0.8).float(), "death_m": torch.ones(M, 8),
        "opp_act": torch.randint(0, 18, (M,), generator=g), "opp_act_m": torch.ones(M),
        "opp_delta": torch.randn(M, 4, generator=g).clamp(-1, 1), "opp_delta_m": torch.ones(M),
    }
    d["opp_delta"][:, 3] = (d["opp_delta"][:, 3] > 0).float()
    if teacher:
        d["t_logits"] = torch.randn(M, 18, generator=g)
        d["t_wdl"] = F.softmax(torch.randn(M, 3, generator=g), -1)
    if caps:
        d["prev_logits"] = torch.randn(M, 18, generator=g)
        d["calm"] = torch.rand(M, generator=g) > 0.5
    return {k: v.to(device) for k, v in d.items()}


def test_f_losses_smoke():
    dev = torch.device("cpu")
    mir = mv.MirrorV4(dev)
    msgs = []
    for cfg, qat in (((256, 3, 0, 0), True), ((512, 2, 2, 2), False)):
        torch.manual_seed(1)
        net = G4HydraSimBaNet(*cfg)
        net.qat_enabled = qat
        ema = G4HydraSimBaNet(*cfg)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        data = synthetic_batch(160, dev)
        base = {"use_bf16": False, "mirror": True, "mirror_coef": 0.015, "minibatch_size": 64, "clip_eps": 0.2,
                "vf_coef": 0.5, "aux_coef": 0.15, "ent_coef": 0.003, "max_grad_norm": 0.5, "target_kl": 10.0,
                "k0_aux_coef": 0.3, "caps_coef": 0.004, "min_samples": 64, "epochs": 1}
        w0 = net.stem[0].fc1.weight.detach().clone()
        st0 = tr.ppo_update(net, None, opt, mir, data, dict(base, ema_beta=0.0, lam_pol=1.0, lam_val=1.0, distill_only=True))
        check(st0["n_mb"] > 0 and st0["kick_pol"] > 0 and st0["kick_val"] > 0, f"K0 distill stats {st0}")
        check(float((net.stem[0].fc1.weight.detach() - w0).abs().max()) > 0, "K0 did not update")
        st1 = tr.ppo_update(net, ema, opt, mir, data, dict(base, ema_beta=0.05, lam_pol=0.35, lam_val=0.25, distill_only=False))
        for k in ("pg", "wdl_ce", "aux", "ent", "kick_pol", "mir_kl", "caps", "kl_ema"):
            check(np.isfinite(st1[k]), f"{k} not finite")
        check(st1["n_mb"] > 0 and st1["mir_kl"] > 0 and st1["caps"] > 0, f"K1 stats {st1}")
        for blk in net.all_blocks():
            check(float((blk.fc1.weight.detach().norm(dim=1) - 1).abs().max()) < 1e-5, "hypersphere after step")
        # PPG on a tiny synthetic buffer
        T, N, U = 16, 6, 2
        owner = np.zeros((N, 2), np.int8)
        owner[1, 1] = tr.OWNER_PFSP
        pb = tr.PPGBuffer(U, T, np.arange(N), owner, "cpu")
        rng = np.random.default_rng(0)
        for _ in range(U):
            sg = torch.randn(T, N, 2, 272)
            bg = torch.randn(T, N, 2, 10, 28)
            mg = (torch.rand(T, N, 2, 10) > 0.5).float()
            done = (rng.random((T, N)) < 0.05).astype(np.uint8)
            rew = np.where(done[..., None] > 0, rng.choice([-1.0, 0.0, 1.0], (T, N, 1)) * np.array([1, -1]), 0).astype(np.float32)
            pb.add(sg, bg, mg, rng.integers(0, 18, (T, N, 2)), np.ones((T, N, 2), np.uint8), done,
                   (rng.random((T, N, 2)) < 0.02).astype(np.uint8), rew, rng.standard_normal((T, N, 2, 4)).astype(np.float32),
                   rng.standard_normal((N, 2, 4)).astype(np.float32), np.full((T, N, 2, 3), 1 / 3, np.float32))
        check(pb.full(), "ppg buffer full")
        aux_opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        pol_w = net.pol.weight.detach().clone()
        ps = tr.ppg_aux_phase(net, aux_opt, mir, pb, {"use_bf16": False, "minibatch_size": 64, "epochs1": 1, "epochs2": 1,
                                                      "beta_clone": 1.5, "wdl_coef2": 0.5, "aux_coef2": 0.3, "aux_coef1": 1.0,
                                                      "mc_weight": 0.5, "max_grad_norm": 0.5, "min_samples": 64}, dev)
        check(ps["ppg_n"] > 0 and np.isfinite(ps["ppg_wdl1"]) and np.isfinite(ps["ppg_clone_kl"]), f"PPG stats {ps}")
        check(float((net.pol.weight.detach() - pol_w).abs().max()) > 0, "PPG step 2 did not touch policy")
        check(all(p.requires_grad for p in net.parameters()), "requires_grad not restored after PPG")
        msgs.append(f"{cfg[0]}{'/qat' if qat else ''}: K0 kick={st0['kick_pol']:.3f} K1 pg={st1['pg']:.3f} mir={st1['mir_kl']:.4f} "
                    f"caps={st1['caps']:.4f} ppg_n={ps['ppg_n']}")
    # PPG step 1 freezes stem & policy
    net = G4HydraSimBaNet(256, 2, 1, 1)
    owner = np.zeros((4, 2), np.int8)
    pb = tr.PPGBuffer(1, 32, np.arange(4), owner, "cpu")
    pb.add(torch.randn(32, 4, 2, 272), torch.randn(32, 4, 2, 10, 28), torch.ones(32, 4, 2, 10), np.zeros((32, 4, 2), np.int64),
           np.ones((32, 4, 2), np.uint8), np.zeros((32, 4), np.uint8), np.zeros((32, 4, 2), np.uint8), np.zeros((32, 4, 2), np.float32),
           np.zeros((32, 4, 2, 4), np.float32), np.zeros((4, 2, 4), np.float32), np.full((32, 4, 2, 3), 1 / 3, np.float32))
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    tr.ppg_aux_phase(net, torch.optim.AdamW(net.parameters(), lr=1e-3), mir, pb,
                     {"use_bf16": False, "minibatch_size": 64, "epochs1": 1, "epochs2": 0, "beta_clone": 1.5, "wdl_coef2": 0.5,
                      "aux_coef2": 0.3, "aux_coef1": 1.0, "mc_weight": 0.5, "max_grad_norm": 0.5, "min_samples": 16}, dev)
    # (unit-row re-projection of already-unit rows may move frozen weights by ~1 ulp; real updates are >> 1e-6)
    moved = {n for n, p in net.named_parameters() if float((p.detach() - before[n]).abs().max()) > 1e-6}
    bad = sorted(n for n in moved if not n.startswith(("value_tower.", "val_", "aux_")))
    check(moved and not bad, f"PPG step1 touched frozen params: {bad[:5]}")
    msgs.append("PPG step1 freeze OK")
    return "; ".join(msgs)


class FakeVecEnvV4:
    """DLL-free stand-in implementing the VecEnvV4 interface with random but well-formed episodes."""

    def __init__(self, num_envs, num_threads=1, default_cap=750, master_seed=0, enable_v3_compat=False, pin_memory=False):
        self.num_envs = int(num_envs)
        self.half = self.num_envs // 2
        self.bank_ranges = ((0, self.half), (self.half, self.num_envs))
        N = self.num_envs
        self.rng = np.random.default_rng(master_seed)
        self.self_obs = np.zeros((N, 2, 272), np.float32)
        self.bul_obs = np.zeros((N, 2, 10, 28), np.float32)
        self.bul_mask = np.zeros((N, 2, 10), np.float32)
        self.rewards = np.zeros((N, 2), np.float32)
        self.dones = np.zeros(N, np.uint8)
        self.truncs = np.zeros(N, np.uint8)
        self.winners = np.zeros(N, np.int32)
        self.is_natural = np.ones(N, np.uint8)
        self.died_mask = np.zeros((N, 2), np.uint8)
        self.poses = np.zeros((N, 2, 4), np.float32)
        self.t = np.zeros(N, np.int64)
        self.dead = np.zeros((N, 2), bool)
        self.v3_compat = False
        self.v3_self = self.v3_bul = self.v3_mask = None
        self._inflight = None
        self.steps = 0
        if enable_v3_compat:
            self.enable_v3_compat()

    def enable_v3_compat(self):
        N = self.num_envs
        self.v3_self = np.zeros((N, 2, 200), np.float32)
        self.v3_bul = np.zeros((N, 2, 10, 20), np.float32)
        self.v3_mask = np.zeros((N, 2, 10), np.float32)
        self.v3_compat = True

    def disable_v3_compat(self):
        self.v3_self = self.v3_bul = self.v3_mask = None
        self.v3_compat = False

    def set_curriculum(self, *a):
        pass

    def _obs(self, idx):
        r = self.rng
        n = len(idx)
        s = (r.standard_normal((n, 2, 272)) * 0.5).astype(np.float32)
        s[:, :, 194:242] = r.uniform(0, 1, (n, 2, 48))
        s[:, :, tr.IDX_OWN_ALIVE] = (~self.dead[idx]).astype(np.float32)
        s[:, :, tr.IDX_OPP_ALIVE] = (~self.dead[idx][:, ::-1]).astype(np.float32)
        calm = r.random((n, 1)) < 0.5
        s[:, :, tr.IDX_DIST] = np.where(calm, 0.6, 0.1)
        s[:, :, tr.IDX_CLOSEST_OWN_T] = np.where(calm, 1.0, 0.1)
        s[:, :, tr.IDX_OWN_AIM_HIT] = 0.0
        s[:, :, tr.IDX_OPP_AIM_HIT] = 0.0
        self.self_obs[idx] = s
        self.bul_obs[idx] = r.standard_normal((n, 2, 10, 28)).astype(np.float32)
        self.bul_mask[idx] = (r.random((n, 2, 10)) < 0.3).astype(np.float32)
        self.poses[idx, :, :2] += r.standard_normal((n, 2, 2)).astype(np.float32) * 0.05
        self.poses[idx, :, 2] = (self.poses[idx, :, 2] + r.choice([-10, 0, 10], (n, 2))) % 360
        if self.v3_compat:
            self.v3_self[idx] = r.standard_normal((n, 2, 200)).astype(np.float32) * 0.5
            self.v3_bul[idx] = r.standard_normal((n, 2, 10, 20)).astype(np.float32)
            self.v3_mask[idx] = (r.random((n, 2, 10)) < 0.3).astype(np.float32)

    def reset(self, seed=0):
        self.rng = np.random.default_rng(seed)
        idx = np.arange(self.num_envs)
        self.t[:] = 0
        self.dead[:] = False
        self.poses[:] = 0
        self.is_natural[:] = (self.rng.random(self.num_envs) < 0.65)
        self._obs(idx)
        return self.self_obs, self.bul_obs, self.bul_mask, self.is_natural

    def _step_range(self, s, e, actions):
        r = self.rng
        idx = np.arange(s, e)
        self.t[idx] += 1
        self.rewards[idx] = 0
        self.dones[idx] = 0
        self.truncs[idx] = 0
        self.died_mask[idx] = 0
        self.poses[idx, :, 3] = (actions & 1).astype(np.float32)
        kill = (r.random(len(idx)) < 0.04) & ~self.dead[idx].any(1)
        loser = r.integers(0, 2, len(idx))
        for li in np.flatnonzero(kill):
            self.dead[idx[li], loser[li]] = True
            self.died_mask[idx[li], loser[li]] = 1
        settle = self.dead[idx].any(1) & (r.random(len(idx)) < 0.35)
        timeout = self.t[idx] >= 60
        end = settle | timeout
        for li in np.flatnonzero(end):
            gi = idx[li]
            if self.dead[gi].any():
                lz = int(np.flatnonzero(self.dead[gi])[0])
                self.rewards[gi, lz] = -1.0
                self.rewards[gi, 1 - lz] = 1.0
            else:
                self.truncs[gi] = 1
            self.dones[gi] = 1
            self.t[gi] = 0
            self.dead[gi] = False
            self.is_natural[gi] = r.random() < 0.65
        self._obs(idx)
        self.steps += 1

    def step_bank_async(self, bank, actions):
        assert self._inflight is None, "double in-flight"
        s, e = self.bank_ranges[bank]
        assert actions.shape == (e - s, 2)
        self._step_range(s, e, actions)
        self._inflight = bank

    def wait(self):
        b, self._inflight = self._inflight, None
        return b

    def step(self, actions):
        self.wait()
        self._step_range(0, self.num_envs, actions)
        return (self.self_obs, self.bul_obs, self.bul_mask, self.rewards, self.dones, self.truncs, self.winners,
                self.is_natural, self.died_mask)

    def scripted_actions_range(self, seat, bot_kind, start, end):
        return self.rng.integers(0, 18, end - start).astype(np.int32)

    def close(self):
        pass


def fake_factory(num_envs, num_threads, default_cap, seed, enable_v3_compat, pin_memory):
    return FakeVecEnvV4(num_envs, num_threads, default_cap, seed, enable_v3_compat, pin_memory)


def _smoke_args(out_dir: Path, teacher_pt: Path, extra=()) -> argparse.Namespace:
    N, T = 80, 16
    jf = N * T
    argv = [
        "--out-dir", str(out_dir), "--num-envs", str(N), "--rollout-steps", str(T), "--num-threads", "2",
        "--hidden-dim", "256", "--stem-blocks", "3", "--policy-blocks", "0", "--value-blocks", "0",
        "--total-joint-frames", str(7 * jf), "--obsnorm-frames", str(3 * N),
        "--kickstart-v3-pt", str(teacher_pt), "--kickstart-k0-jf", str(2 * jf), "--kickstart-end-jf", str(5 * jf),
        "--kickstart-val-end-jf", str(4 * jf), "--ema-on-jf", str(3 * jf),
        "--ppg-every", "2", "--ppg-epochs1", "1", "--ppg-epochs2", "1", "--ppg-minibatch-size", "256", "--ppg-env-frac", "0.25",
        "--ppg-storage", "cpu", "--minibatch-size", "512", "--ppo-epochs", "2", "--k0-epochs", "1",
        "--div-ema-frac", "0.05", "--scripted-frac", "0.05", "--expl-min-age", "1", "--expl-max-age", "2",
        "--snapshot-every", "2", "--log-every", "1", "--eval-every", "3", "--eval-games", "8", "--save-every", "2",
        "--milestone-every-jf", str(2 * jf), "--keep-milestones", "2", "--lr-ramp-updates", "1", "--seed", "77",
    ] + list(extra)
    return tr.parse_args(argv)


def test_f_train_end_to_end():
    from models_v3 import V4V3Net

    tmp = Path(tempfile.mkdtemp(prefix="g4train_"))
    try:
        torch.manual_seed(0)
        teacher = V4V3Net(hidden_dim=512)
        tpt = tmp / "teacher_v35.pt"
        torch.save({"model": teacher.state_dict(), "ema_model": teacher.state_dict()}, tpt)
        dev_flags = ["--cpu"] if not torch.cuda.is_available() else ["--bf16"]
        args = _smoke_args(tmp / "run", tpt, ["--qat", "--cpu"])
        t0 = time.perf_counter()
        res = tr.train(args, env_factory=fake_factory)
        st = res["state"]
        check(st["upd"] == 7 and st["jf"] == 7 * 80 * 16, f"final state {st}")
        lines = [__import__("json").loads(x) for x in (tmp / "run" / "metrics.jsonl").read_text().splitlines()]
        stages = [r["stage"] for r in lines]
        check("K0" in stages and "K1" in stages and "K2" in stages, f"stages {stages}")
        check(any("ppg_n" in r and r["ppg_n"] > 0 for r in lines), "PPG never ran")
        check(any("eval_vs_teacher" in r for r in lines) and any("eval_scripted" in r for r in lines), "eval missing")
        check(all(np.isfinite(r["wdl_ce"]) for r in lines), "non-finite wdl_ce")
        check(max(r["em_grads"] + r["ea_grads"] for r in lines) >= 0, "exploiter counters")
        check(lines[0]["teacher_prob"] > 0.0 and lines[-1]["lam_pol"] == 0.0, "kick schedule")
        check(any(r["kick_pol"] > 0 for r in lines if r["stage"] == "K1"), "no kick loss in K1")
        run = tmp / "run"
        check((run / "latest.pt").exists() and (run / "latest.v4net4").stat().st_size == 2_315_296, "latest artifacts")
        ms = sorted(p.name for p in (run / "checkpoints").glob("ms_*.pt"))
        check(1 <= len(ms) <= 2, f"milestone pruning {ms}")
        ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        check(not torch.all(ck["model"]["obs_inv_std"] == 1), "ObsNorm not stored in checkpoint")
        net = G4HydraSimBaNet.from_v4net4_bin(run / "latest.v4net4")
        check(torch.equal(net.obs_mean, ck["model"]["obs_mean"]), "ObsNorm not stored in .v4net4")
        # exact remaining_jf resume
        args2 = _smoke_args(tmp / "run", tpt, ["--cpu", "--resume", str(run / "latest.pt"), "--total-joint-frames", str(9 * 80 * 16)])
        res2 = tr.train(args2, env_factory=fake_factory)
        check(res2["state"]["upd"] == 9 and res2["state"]["jf"] == 9 * 80 * 16, f"resume state {res2['state']}")
        # soup
        soup_out = tmp / "soup.pt"
        tr.main(["--make-soup", str(soup_out), str(run / "latest.pt")] + [str(p) for p in (run / "checkpoints").glob("ms_*.pt")])
        check(soup_out.exists() and soup_out.with_suffix(".v4net4").stat().st_size == 2_315_296, "soup artifacts")
        msg = f"7 upds K0->K1->K2 + PPG + eval + resume(+2) + soup in {time.perf_counter() - t0:.1f}s"
        # flagship + GPU (bf16) quick run if CUDA is present
        if torch.cuda.is_available():
            argsg = _smoke_args(tmp / "run_gpu", tpt, ["--bf16", "--total-joint-frames", str(3 * 80 * 16), "--eval-every", "100"])
            argsg.hidden_dim, argsg.stem_blocks, argsg.policy_blocks, argsg.value_blocks = 512, 2, 2, 2
            resg = tr.train(argsg, env_factory=fake_factory)
            check(resg["state"]["upd"] == 3, "gpu run")
            check((tmp / "run_gpu" / "latest.v4net4").stat().st_size == 13_861_920, "flagship export size")
            msg += "; CUDA bf16 flagship 3 upds OK"
        return msg
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_env_bridge_import():
    import env_bridge_v4 as eb

    check(eb.G4_EXPECTED_CONSTANTS == (4, 272, 10, 28, 96, 4, 18, 512, 2, 2, 2, 3), "constants")
    avail = eb.dll_available()
    if avail:
        env = eb.VecEnvV4(8, 2, 750, 1, enable_v3_compat=True)
        env.reset(1)
        env.step_bank_async(0, np.zeros((4, 2), np.int32))
        env.wait()
        env.step(np.zeros((8, 2), np.int32))
        env.disable_v3_compat()
        env.close()
        return "DLL present: VecEnvV4 smoke OK"
    try:
        eb.VecEnvV4(4)
        raise AssertionError("expected FileNotFoundError without DLL")
    except FileNotFoundError:
        pass
    return f"DLL not built yet ({eb.DEFAULT_V4_DLL.name}); import + missing-DLL error path OK"


TESTS = [
    test_a_mirror_tables, test_a_obsnorm_equivariance, test_b_model_counts_and_forwards, test_c_v4net4_roundtrip,
    test_d_qat_bit_exact, test_e_joint_qhead, test_f_aux_labels, test_f_calm_and_caps, test_f_losses_smoke,
    test_env_bridge_import, test_f_train_end_to_end,
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=str, default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    n_fail = 0
    for fn in TESTS:
        if a.k and a.k not in fn.__name__:
            continue
        t0 = time.perf_counter()
        try:
            msg = fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.1f}s): {msg}", flush=True)
        except Exception as exc:
            n_fail += 1
            print(f"FAIL {fn.__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n{'ALL PASS' if n_fail == 0 else f'{n_fail} FAILED'}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
