"""Run the Phase 3 trainer CLIs against ABI shards and the real VecEnvV4 library.

Pass --valcal-shards or --qhead-shards to also smoke-test collector output.
Use --dll to select a nondefault Windows DLL or Linux shared library.
"""
from __future__ import annotations

import argparse
import math
import py_compile
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import numpy as np
import torch

from env_bridge_v4 import resolve_dll_path
from models_v4 import G4HydraSimBaNet, G4JointQHead

TRAIN_DIR = Path(__file__).resolve().parent
SCRIPTS = ("train_g4_fastroll.py", "train_g4_valcal.py", "train_g4_qhead.py", "v4_phase3_tests.py")
VALUE_PREFIXES = ("value_tower.", "val_wdl.", "val_legacy.")


def write_shard(path: Path, magic: bytes, dims: tuple[int, int, int], payload: bytes,
                declared: int) -> None:
    path.write_bytes(struct.pack("<8s4i", magic, *dims, declared) + payload)


def build_teacher(root: Path) -> tuple[G4HydraSimBaNet, Path, Path]:
    torch.manual_seed(733)
    model = G4HydraSimBaNet().eval()
    with torch.no_grad():
        # A mirror-invariant action with a clear margin makes the short smoke test reproducible.
        model.pol.bias[8] = 1.0
        model.obs_mean[0] = 0.125
        model.obs_inv_std[0] = 1.25
    pt_path, bin_path = root / "hydra.pt", root / "hydra.v4net4"
    state = model.state_dict()
    main = {**state, "pol.bias": torch.zeros_like(model.pol.bias)}
    torch.save({"model_config": model.config(), "ema_model": state, "model": main}, pt_path)
    model.export_v4net4_bin(bin_path)
    return model, pt_path, bin_path


def make_valcal_shards(root: Path) -> None:
    rng = np.random.default_rng(812)
    count = 240
    labels = np.arange(count) % 3
    flat = rng.normal(0, 0.10, size=(count, 562)).astype("<f4")
    # A mirror-even sensor identifies each class with realistic masked bullet inputs.
    flat[:, 0] += np.array([-2, 0, 2])[labels]
    flat[:, 19] += np.array([0, 2, 0])[labels]
    flat[:, 552:] = (rng.random((count, 10)) < 0.15).astype(np.float32)
    data = bytearray()
    for i in range(count):
        outcome = np.eye(3, dtype=np.float32)[labels[i]]
        searched = i % 2
        search = float(outcome[0] - outcome[2]) * 0.8 if searched else 0.0
        data.extend(flat[i].tobytes())
        data.extend(struct.pack("<4fBBH", *outcome, search, i % 2, searched, i % 750))
    assert len(data) == count * 2268
    cut = count // 2 * 2268
    write_shard(root / "valcal-a.bin", b"G4VCAL01", (272, 10, 28), data[:cut], count // 2)
    write_shard(root / "valcal-b.bin", b"G4VCAL01", (272, 10, 28), data[cut:], 0)


def make_qdata_shards(root: Path, hidden: int) -> list[str]:
    rng = np.random.default_rng(482 + hidden)
    count = 640
    data = bytearray()
    action_strength = np.linspace(-0.55, 0.55, 18)
    for i in range(count):
        h0, h1 = rng.normal(0, 0.08, size=(2, hidden)).astype("<f4")
        h0[0] = h1[0] = 1.0
        h0[1], h1[1] = rng.uniform(-1, 1, 2)
        row, col = (rng.choice(18, 8, replace=False).astype("<i4") for _ in range(2))
        u0 = action_strength[row] * (1 + 0.18 * h0[1]) + 0.2 * h0[1]
        u1 = action_strength[col] * (1 + 0.18 * h1[1]) + 0.2 * h1[1]
        q = np.tanh(u0[:, None] - u1[None, :]).astype("<f4")
        valid = (rng.random((8, 8)) > 0.12).astype("<f4")
        if i % 4 == 0:
            valid[7] = 0
            valid[:, 7] = 0
        q[valid == 0] = 1.0  # A masked payoff must not affect training or validation.
        data.extend(b"".join(field.tobytes() for field in (h0, h1, row, col, q, valid)))
    record_bytes = {256: 2624, 512: 4672}[hidden]
    assert len(data) == count * record_bytes
    paths = [root / f"qdata-{hidden}-{letter}.bin" for letter in ("a", "b")]
    cut = count // 2 * record_bytes
    write_shard(paths[0], b"G4QDAT01", (hidden, 8, 18), data[:cut], 0)
    write_shard(paths[1], b"G4QDAT01", (hidden, 8, 18), data[cut:], count // 2)
    return [str(path) for path in paths]


def run_trainer(script: str, common: list[str], *args: str | Path, timeout: int | None = 300) -> str:
    cmd = [sys.executable, "-B", "-u", str(TRAIN_DIR / script), *common, *map(str, args)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise AssertionError(f"{script} exited {result.returncode}\n{result.stdout}")
    return result.stdout


def test_valcal(root: Path, common: list[str], checkpoint: Path, source: G4HydraSimBaNet,
                shards: list[str], synthetic: bool) -> None:
    pt, net = root / "calibrated.pt", root / "calibrated.v4net4"
    run_trainer("train_g4_valcal.py", common, "--ckpt", checkpoint, "--shards", *shards,
                "--out-pt", pt, "--out-v4net4", net, "--epochs", "6" if synthetic else "1",
                "--batch-size", "64" if synthetic else "8192", "--lr", "0.001",
                "--search-blend", "0.10", "--qat", timeout=300 if synthetic else None)
    saved = torch.load(pt, map_location="cpu", weights_only=True)
    metrics = saved["metrics"]
    before, after = metrics["before_val"], metrics["after_val"]
    assert metrics["policy_param_drift"] == metrics["policy_logit_drift"] == 0.0, metrics
    assert all(math.isfinite(value) for value in before.values())
    assert all(math.isfinite(value) for value in after.values())
    assert net.stat().st_size == 13_861_920
    restored = G4HydraSimBaNet.from_v4net4_bin(net)
    state = source.state_dict()
    # Binary checkpoints contain only the exported heads. Aux heads are freshly initialized.
    excluded = VALUE_PREFIXES + (("aux_",) if checkpoint.suffix.lower() == ".v4net4" else ())
    for k, tensor in state.items():
        if not k.startswith(excluded):
            assert torch.equal(tensor, saved["model"][k]), k
    test_obs = (torch.randn(32, 272), torch.randn(32, 10, 28), torch.ones(32, 10))
    with torch.no_grad():
        assert torch.equal(source.forward_policy_only(*test_obs), restored.forward_policy_only(*test_obs))
    if synthetic:
        assert after["wdl_ce"] < before["wdl_ce"], metrics
        assert not torch.equal(state["value_tower.0.fc1.weight"], restored.value_tower[0].fc1.weight)
        assert not torch.equal(state["val_legacy.weight"], restored.val_legacy.weight)
    print(f"PASS ValCal {'synthetic' if synthetic else 'collector'} | policy drift=0.0000 | "
          f"WDL CE {before['wdl_ce']:.5f} -> {after['wdl_ce']:.5f} | V4NET004 {net.stat().st_size:,} B", flush=True)


def test_qhead(root: Path, common: list[str], shards: list[str], synthetic: bool) -> None:
    pt, net = root / "qhead.pt", root / "qhead.v4qmat"
    run_trainer("train_g4_qhead.py", common, "--shards", *shards, "--out-pt", pt,
                "--out-v4qmat", net, "--epochs", "18" if synthetic else "1",
                "--batch-size", "64" if synthetic else "2048", "--lr", "0.004",
                timeout=300 if synthetic else None)
    checkpoint = torch.load(pt, map_location="cpu", weights_only=True)
    metrics = checkpoint["metrics"]
    before, after = metrics["before_val"], metrics["after_val"]
    hidden = checkpoint["hidden_dim"]
    assert hidden in (256, 512)
    assert after["swap_err"] == 0.0, metrics
    if synthetic:
        assert after["mae"] < before["mae"], metrics
        assert after["row_rank_acc%"] >= 85.0, metrics
    assert math.isfinite(after["rmse"])
    data = net.read_bytes()
    header = struct.unpack_from("<8s4i", data)
    assert header == (b"V4QMAT02", hidden, 18, 16, 0), header
    assert len(data) == 24 + 4 * 2 * 18 * (16 + 1) * (hidden + 1)
    state = checkpoint["qhead"]
    tensors = [state[f"{layer}.{field}"].numpy().ravel()
               for layer in ("u_proj", "v_proj", "b_own", "b_opp") for field in ("weight", "bias")]
    np.testing.assert_array_equal(np.frombuffer(data, dtype="<f4", offset=24), np.concatenate(tensors))
    head = G4JointQHead(hidden).eval()
    head.load_state_dict(state)
    h0, h1 = torch.randn(8, hidden), torch.randn(8, hidden)
    with torch.no_grad():
        assert (head(h0, h1) + head(h1, h0).transpose(1, 2)).abs().max().item() == 0.0
    print(f"PASS Q-head {'synthetic' if synthetic else 'collector'} H={hidden} | "
          f"MAE {before['mae']:.5f} -> {after['mae']:.5f} | row rank {after['row_rank_acc%']:.2f}% | "
          f"swap_err=0.0 | V4QMAT02 {len(data):,} B", flush=True)


def test_fastroll(root: Path, common: list[str], teacher: Path, dll: Path) -> None:
    pt, net = root / "fastroll.pt", root / "fastroll.v4net4"
    stdout = run_trainer("train_g4_fastroll.py", common, "--teacher", teacher, "--out-pt", pt,
                         "--out-v4net4", net, "--num-envs", "16", "--num-threads", "4",
                         "--total-frames", "4096", "--batch-size", "256", "--dll", dll)
    checkpoint = torch.load(pt, map_location="cpu", weights_only=True)
    metrics = checkpoint["metrics"]
    before, after = metrics["before"], metrics["after"]
    assert metrics["joint_frames"] == 4096
    assert metrics["float_steps"] == 45 and metrics["qat_steps"] == 19, metrics
    assert "[FastRoll float " in stdout and "[FastRoll QAT " in stdout, stdout
    assert checkpoint["qat_enabled"] and after["jfps"] > 0, metrics
    assert after["kl_pol"] < before["kl_pol"], metrics
    assert after["top1_match%"] > before["top1_match%"], metrics
    assert after["top1_match%"] >= 96.0, metrics
    assert net.stat().st_size == 2_315_296 and metrics["exported_params"] == 578_806
    source = G4HydraSimBaNet.from_v4net4_bin(teacher)
    student = G4HydraSimBaNet.from_v4net4_bin(net)
    assert student.config() == {"hidden_dim": 256, "stem_blocks": 3, "policy_blocks": 0,
                                "value_blocks": 0, "act_kind": source.act_kind}
    for field in ("obs_mean", "obs_inv_std"):
        assert torch.equal(getattr(source, field), getattr(student, field)), field
    print(f"PASS FastRoll real VecEnvV4 | KL {before['kl_pol']:.6f} -> {after['kl_pol']:.6f} | "
          f"top-1 {before['top1_match%']:.2f}% -> {after['top1_match%']:.2f}% | "
          f"V4NET004 {net.stat().st_size:,} B", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--valcal-shards", nargs="+")
    parser.add_argument("--qhead-shards", nargs="+")
    parser.add_argument("--teacher", type=Path, help="Hydra checkpoint for optional collector ValCal smoke test")
    args = parser.parse_args()
    dll = resolve_dll_path(args.dll)
    if not dll.is_file():
        parser.error(f"VecEnvV4 library is required for the FastRoll smoke test: {dll}")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    common = ["--device", device, "--torch-threads", "4"]
    if device == "cuda" and torch.cuda.is_bf16_supported():
        common.append("--bf16")
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="g4-phase3-") as temp:
        root = Path(temp)
        for name in SCRIPTS:
            py_compile.compile(str(TRAIN_DIR / name), cfile=str(root / (name + "c")), doraise=True)
        print("PASS py_compile (4 scripts)", flush=True)
        source, teacher_pt, teacher_net = build_teacher(root)
        make_valcal_shards(root)
        test_valcal(root, common, teacher_pt, source, [str(root / "valcal-*.bin")], synthetic=True)
        for hidden in (512, 256):
            test_qhead(root, common, make_qdata_shards(root, hidden), synthetic=True)
        test_fastroll(root, common, teacher_net, dll)
        if args.valcal_shards:
            from train_g4_fastroll import load_hydra

            checkpoint = args.teacher or teacher_net
            source = load_hydra(checkpoint, torch.device("cpu"))
            test_valcal(root, common, checkpoint, source, args.valcal_shards, synthetic=False)
        if args.qhead_shards:
            test_qhead(root, common, args.qhead_shards, synthetic=False)
    print(f"100% PASS ({device}{' BF16' if '--bf16' in common else ''})", flush=True)


if __name__ == "__main__":
    main()
