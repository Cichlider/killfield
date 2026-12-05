"""Gen 4 cross-language parity: PyTorch ``G4HydraSimBaNet`` vs C++ ``CppG4Net`` + ``VecEnvV4`` smoke.

Checks (GEN4_ABI_SPEC §4-5):
  1. VecEnvV4: constants, reset, double-buffered bank stepping (async bank == sync full step bit-exact),
     v3_compat on/off, finite observations, bullet masks in {0,1}.
  2. FP32: PyTorch forward vs C++ quant_mode=0 on real env observations: max |diff| < 1e-5 on logits / wdl /
     legacy, and max |diff| / (1 + |x|) < 1e-5 on emb_val = h_val (RMS-1 vectors with entries up to ~10).
  3. INT8: PyTorch QAT fake-quant vs C++ quant_mode=1 (AVX-VNNI W8A8): median |logit diff| < 1e-6 (identical
     integer formula), argmax match >= 99.9%, max |diff| < 1e-2 (only single-level rounding flips).  (The integer formula is identical -- median diff ~1e-6 -- but FP32 block inputs differ by ~1e-6
     between AVX and PyTorch summation orders, so a few % of states flip ONE uint8 level at a rounding boundary
     (~1e-2 change).  Max diff and the flipped-state fraction are always printed.)
for both V4-Hydra-SimBa (512, 2+2+2) and V4-FastRoll (256, 3+0+0), SCReLU and ClippedSiLU.

    python v4/train/parity_check_v4.py [--weights some.v4net4] [--states 4096]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from env_bridge_v4 import CppG4Net, VecEnvV4  # noqa: E402
from mirror_v4 import data_driven_norm_mask, symmetrize_obs_stats  # noqa: E402
from models_v4 import G4HydraSimBaNet  # noqa: E402

FAILS: list = []


def report(ok: bool, msg: str) -> None:
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def collect_states(num_states: int, threads: int, seed: int):
    N = 64
    # Test bit-exact split-bank vs full-pool equivalence with snap_prob=0.0 (worker-local snapshot rings
    # depend on worker-to-env partitioning when snap_prob > 0).
    env = VecEnvV4(N, threads, 750, seed, enable_v3_compat=True)
    env.set_curriculum(0.0, 0.15, 0.75, 0.0)
    env.reset(seed)
    ref = VecEnvV4(N, threads, 750, seed, enable_v3_compat=True)
    ref.set_curriculum(0.0, 0.15, 0.75, 0.0)
    ref.reset(seed)
    rng = np.random.default_rng(seed)
    S, B, M = [], [], []
    bank_mismatch = 0
    dones = 0
    steps = max(400, (num_states + 2 * N - 1) // (2 * N))
    keep_every = max(1, steps // max(1, (num_states + 2 * N - 1) // (2 * N)))
    for t in range(steps):
        if t % keep_every == 0:
            S.append(env.self_obs.reshape(-1, 272).copy())
            B.append(env.bul_obs.reshape(-1, 10, 28).copy())
            M.append(env.bul_mask.reshape(-1, 10).copy())
        acts = rng.integers(0, 18, (N, 2), dtype=np.int32)
        env.step_bank_async(0, acts[: N // 2])
        env.wait()
        env.step_bank_async(1, acts[N // 2 :])
        env.wait()
        ref.step(acts)
        dones += int(env.dones.sum())
        if not (np.array_equal(env.self_obs, ref.self_obs) and np.array_equal(env.bul_obs, ref.bul_obs)
                and np.array_equal(env.rewards, ref.rewards) and np.array_equal(env.dones, ref.dones)
                and np.array_equal(env.poses, ref.poses) and np.array_equal(env.died_mask, ref.died_mask)
                and (env.v3_self is None or np.array_equal(env.v3_self, ref.v3_self))):
            bank_mismatch += 1
        if t == steps // 2:
            env.disable_v3_compat()
            ref.disable_v3_compat()
    env.close()
    ref.close()
    S = np.concatenate(S)[:num_states]
    B = np.concatenate(B)[:num_states]
    M = np.concatenate(M)[:num_states]
    report(np.isfinite(S).all() and np.isfinite(B).all() and np.isfinite(M).all(), f"VecEnvV4 {len(S)} states finite")
    report(bool(np.isin(M, (0.0, 1.0)).all()), "bullet mask values in {0,1}")
    report(bank_mismatch == 0, f"split-bank async == sync full step ({steps} steps, mismatches={bank_mismatch}, dones={dones})")
    report(dones > 0, f"episodes terminate during smoke (dones={dones})")
    return S, B, M


def compare(net: G4HydraSimBaNet, path: Path, S, B, M, tag: str) -> None:
    net.export_v4net4_bin(path)
    st, bt, mt = torch.from_numpy(S), torch.from_numpy(B), torch.from_numpy(M)
    # FP32
    net.qat_enabled = False
    with torch.no_grad():
        lg, wd, lv, *_ = net(st, bt, mt)
        _, _, hv = net.forward_value_only(st, bt, mt)
    c32 = CppG4Net(path, 0)
    cl, cw, cv, ce = c32.forward_batch(S, B, M)
    c32.close()
    d = {
        "logits": float(np.abs(cl - lg.numpy()).max()), "wdl": float(np.abs(cw - wd.numpy()).max()),
        "legacy": float(np.abs(cv - lv.numpy()).max()), "emb_val": float(np.abs(ce - hv.numpy()).max()),
    }
    emb_rel = float((np.abs(ce - hv.numpy()) / (1.0 + np.abs(hv.numpy()))).max())
    ok = max(d["logits"], d["wdl"], d["legacy"]) < 1e-5 and emb_rel < 1e-5
    report(ok, f"[{tag}] FP32 C++ vs PyTorch max|diff| " + ", ".join(f"{k}={v:.1e}" for k, v in d.items()) + f", emb_rel={emb_rel:.1e}")
    # INT8 vs QAT
    net.qat_enabled = True
    with torch.no_grad():
        ql, qw, qv, *_ = net(st, bt, mt)
    net.qat_enabled = False
    c8 = CppG4Net(path, 1)
    il, iw, iv, _ = c8.forward_batch(S, B, M, want_emb=False)
    c8.close()
    el = np.abs(il - ql.numpy()).max(1)
    ew = np.abs(iw - qw.numpy()).max(1)
    p99 = float(max(np.quantile(el, 0.99), np.quantile(ew, 0.99)))
    am = float((il.argmax(1) == ql.numpy().argmax(1)).mean())
    am_fp = float((il.argmax(1) == lg.numpy().argmax(1)).mean())
    flip = float(((el > 1e-4) | (ew > 1e-4)).mean())
    report(float(np.median(el)) < 1e-6 and am >= 0.999 and max(el.max(), ew.max()) < 1e-2,
           f"[{tag}] INT8 C++ vs QAT median|logit|={np.median(el):.1e} p99={p99:.1e} max|logit|={el.max():.1e} "
           f"max|wdl|={ew.max():.1e} states>1e-4={100 * flip:.2f}% argmax={100 * am:.2f}% (C++ INT8 vs FP32 argmax {100 * am_fp:.2f}%)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=404001)
    ap.add_argument("--weights", type=str, default=None, help="Also check this trained .v4net4")
    a = ap.parse_args()
    torch.manual_seed(20261122)
    torch.set_num_threads(4)
    S, B, M = collect_states(a.states, a.threads, a.seed)
    vmin, vmax = S.min(0), S.max(0)
    binary = np.all((S == 0) | (S == 1), axis=0)
    mu, inv = symmetrize_obs_stats(S.astype(np.float64).mean(0), S.astype(np.float64).var(0), data_driven_norm_mask(vmin, vmax, binary))
    tmp = Path(tempfile.mkdtemp(prefix="g4parity_"))
    for cfg in ((512, 2, 2, 2), (256, 3, 0, 0)):
        for act_kind in (0, 1):
            net = G4HydraSimBaNet(*cfg, act_kind=act_kind).eval()
            net.set_obs_norm(mu, inv)
            with torch.no_grad():
                for blk in net.all_blocks():
                    blk.s1.uniform_(0.8, 2.5)
                    blk.fc1.bias.uniform_(-0.2, 0.5)
                    blk.alpha.uniform_(0.1, 0.9)
            compare(net, tmp / f"rand_{cfg[0]}_{act_kind}.v4net4", S, B, M, f"{cfg[0]}/{cfg[1]}+{cfg[2]}+{cfg[3]} act{act_kind}")
    if a.weights:
        net = G4HydraSimBaNet.from_v4net4_bin(a.weights).eval()
        compare(net, tmp / "trained.v4net4", S, B, M, f"trained {Path(a.weights).name}")
    print(f"\n{'ALL PARITY PASS' if not FAILS else f'{len(FAILS)} PARITY FAIL'}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
