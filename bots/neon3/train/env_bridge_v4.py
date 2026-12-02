"""Zero-copy ctypes bridge to v4/build/tt_vec_env_v4.dll / libtt_vec_env_v4.so (Gen 4 Schema V4, GEN4_ABI_SPEC §5).

- ``VecEnvV4``: double-buffered split-bank vectorized env.  ``num_envs`` is split into Bank 0 ``[0, half)`` and
  Bank 1 ``[half, num_envs)``.  All per-env buffers are C-contiguous full-size arrays; each bank owns the
  contiguous row slice of every array, so ``step_bank_async(bank)`` writes only that bank's memory while the
  other bank is read by the GPU.  Optional exact Schema V3 observations (``v3_self/v3_bul/v3_mask``) exist only
  while ``enable_v3_compat=True`` and are freed by ``disable_v3_compat()``.
- ``CppG4Net``: C++ V4NET004 runtime (fp32 / int8) parity hook.

Buffers may be allocated in CUDA-pinned host memory (``pin_memory=True``) so torch H2D copies are DMA-direct.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

G4_SCHEMA_VERSION = 4
G4_SELF_DIM = 272
G4_MAX_BULLETS = 10
G4_BULLET_DIM = 28
G4_BULLET_HIDDEN = 96
G4_ATTN_HEADS = 4
G4_NUM_ACTIONS = 18
G4_DEFAULT_HIDDEN = 512
G4_DEFAULT_STEM = 2
G4_DEFAULT_POLICY = 2
G4_DEFAULT_VALUE = 2
G4_WDL_DIM = 3
G4_EXPECTED_CONSTANTS = (4, 272, 10, 28, 96, 4, 18, 512, 2, 2, 2, 3)
G4_POSE_DIM = 4  # {x/scale, y/scale, rot_deg, fired_this_tick}

V3_SELF_DIM = 200
V3_BULLET_DIM = 20

_LIB_NAME = "tt_vec_env_v4.dll" if sys.platform == "win32" else "libtt_vec_env_v4.so"
DEFAULT_V4_DLL = Path(__file__).resolve().parent.parent / "build" / _LIB_NAME

_c_i32_p = ctypes.POINTER(ctypes.c_int32)
_c_f32_p = ctypes.POINTER(ctypes.c_float)
_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_void_p = ctypes.c_void_p

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def resolve_dll_path(dll_path: Path | str | None = None) -> Path:
    if dll_path is not None:
        return Path(dll_path)
    env = os.environ.get("TT_VEC_ENV_V4_DLL")
    return Path(env) if env else DEFAULT_V4_DLL


def dll_available(dll_path: Path | str | None = None) -> bool:
    return resolve_dll_path(dll_path).exists()


def _load_v4_dll(dll_path: Path | str | None = None) -> ctypes.CDLL:
    path = resolve_dll_path(dll_path).resolve()
    key = str(path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Build the Gen 4 C++ library (v4/cpp) first.")
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(path.parent))
        except OSError:
            pass
    lib = ctypes.CDLL(str(path))

    lib.v4_g4_get_constants.argtypes = [_c_i32_p]
    lib.v4_g4_get_constants.restype = None
    lib.v4_g4_pool_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
    lib.v4_g4_pool_create.restype = _c_void_p
    lib.v4_g4_pool_destroy.argtypes = [_c_void_p]
    lib.v4_g4_pool_destroy.restype = None
    lib.v4_g4_pool_set_curriculum.argtypes = [_c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.v4_g4_pool_set_curriculum.restype = None
    lib.v4_g4_pool_reset_all.argtypes = [
        _c_void_p, ctypes.c_uint64,
        _c_f32_p, _c_f32_p, _c_f32_p, _c_u8_p, _c_f32_p,
        _c_f32_p, _c_f32_p, _c_f32_p,
    ]
    lib.v4_g4_pool_reset_all.restype = None
    step_args = [
        _c_i32_p,
        _c_f32_p, _c_f32_p, _c_f32_p,
        _c_f32_p, _c_u8_p, _c_u8_p, _c_i32_p, _c_u8_p, _c_u8_p,
        _c_f32_p,
        _c_f32_p, _c_f32_p, _c_f32_p,
    ]
    lib.v4_g4_pool_step_range_async.argtypes = [_c_void_p, ctypes.c_int32, ctypes.c_int32] + step_args
    lib.v4_g4_pool_step_range_async.restype = None
    lib.v4_g4_pool_wait.argtypes = [_c_void_p]
    lib.v4_g4_pool_wait.restype = None
    lib.v4_g4_pool_step.argtypes = [_c_void_p] + step_args
    lib.v4_g4_pool_step.restype = None
    lib.v4_g4_pool_scripted_actions_range.argtypes = [
        _c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _c_i32_p,
    ]
    lib.v4_g4_pool_scripted_actions_range.restype = None
    lib.v4_g4_net_load.argtypes = [ctypes.c_char_p, ctypes.c_int32]
    lib.v4_g4_net_load.restype = _c_void_p
    lib.v4_g4_net_free.argtypes = [_c_void_p]
    lib.v4_g4_net_free.restype = None
    lib.v4_g4_net_forward_batch.argtypes = [
        _c_void_p, ctypes.c_int32, _c_f32_p, _c_f32_p, _c_f32_p, _c_f32_p, _c_f32_p, _c_f32_p, _c_f32_p,
    ]
    lib.v4_g4_net_forward_batch.restype = None

    consts = (ctypes.c_int32 * 12)()
    lib.v4_g4_get_constants(consts)
    got = tuple(int(x) for x in consts)
    if got != G4_EXPECTED_CONSTANTS:
        raise RuntimeError(f"Gen 4 ABI mismatch: DLL={got}, Python={G4_EXPECTED_CONSTANTS}")
    _LIB_CACHE[key] = lib
    return lib


def _ptr(arr: Optional[np.ndarray], ctype):
    if arr is None:
        return ctypes.cast(None, ctypes.POINTER(ctype))
    assert arr.flags["C_CONTIGUOUS"], "buffer must be C-contiguous"
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _alloc(shape: Tuple[int, ...], dtype, pin_memory: bool, keep: list) -> np.ndarray:
    if pin_memory:
        try:
            import torch

            if torch.cuda.is_available():
                tdt = {
                    np.float32: torch.float32, np.uint8: torch.uint8, np.int32: torch.int32,
                }[np.dtype(dtype).type]
                t = torch.zeros(shape, dtype=tdt, pin_memory=True)
                keep.append(t)  # keep the pinned storage alive
                return t.numpy()
        except Exception:
            pass
    return np.zeros(shape, dtype=dtype)


class VecEnvV4:
    """Multi-threaded 2-seat Schema V4 env with double-buffered split-bank async stepping."""

    BANK_FIELDS = (
        "self_obs", "bul_obs", "bul_mask", "rewards", "dones", "truncs", "winners",
        "is_natural", "died_mask", "poses",
    )
    V3_FIELDS = ("v3_self", "v3_bul", "v3_mask")

    def __init__(
        self,
        num_envs: int,
        num_threads: int = 16,
        default_cap: int = 750,
        master_seed: int = 42,
        dll_path: Path | str | None = None,
        enable_v3_compat: bool = False,
        pin_memory: bool = False,
    ) -> None:
        self.lib = _load_v4_dll(dll_path)
        self.num_envs = int(num_envs)
        assert self.num_envs >= 2 and self.num_envs % 2 == 0, "num_envs must be even (2 banks)"
        self.half = self.num_envs // 2
        self.bank_ranges = ((0, self.half), (self.half, self.num_envs))
        self.num_threads = int(num_threads)
        self.default_cap = int(default_cap)
        self._handle = self.lib.v4_g4_pool_create(self.num_envs, self.num_threads, self.default_cap, int(master_seed))
        if not self._handle:
            raise RuntimeError("v4_g4_pool_create returned NULL")
        self._inflight: Optional[int] = None
        self._pinned_keep: list = []
        N = self.num_envs
        self.pin_memory = bool(pin_memory)
        a = lambda shape, dt: _alloc(shape, dt, self.pin_memory, self._pinned_keep)
        self.self_obs = a((N, 2, G4_SELF_DIM), np.float32)
        self.bul_obs = a((N, 2, G4_MAX_BULLETS, G4_BULLET_DIM), np.float32)
        self.bul_mask = a((N, 2, G4_MAX_BULLETS), np.float32)
        self.rewards = a((N, 2), np.float32)
        self.dones = a((N,), np.uint8)
        self.truncs = a((N,), np.uint8)
        self.winners = a((N,), np.int32)
        self.is_natural = a((N,), np.uint8)
        self.died_mask = a((N, 2), np.uint8)
        self.poses = a((N, 2, G4_POSE_DIM), np.float32)
        self.is_natural[:] = 1
        self._actions = np.zeros((N, 2), dtype=np.int32)
        self.v3_compat = False
        self.v3_self = self.v3_bul = self.v3_mask = None
        if enable_v3_compat:
            self.enable_v3_compat()

    # ------------------------------------------------------------------ v3 compat
    def enable_v3_compat(self) -> None:
        if self.v3_compat:
            return
        N = self.num_envs
        self.v3_self = np.zeros((N, 2, V3_SELF_DIM), dtype=np.float32)
        self.v3_bul = np.zeros((N, 2, G4_MAX_BULLETS, V3_BULLET_DIM), dtype=np.float32)
        self.v3_mask = np.zeros((N, 2, G4_MAX_BULLETS), dtype=np.float32)
        self.v3_compat = True

    def disable_v3_compat(self) -> None:
        self.wait()
        self.v3_self = self.v3_bul = self.v3_mask = None
        self.v3_compat = False

    # ------------------------------------------------------------------ views
    def bank_slice(self, bank: int) -> slice:
        s, e = self.bank_ranges[bank]
        return slice(s, e)

    def bank_view(self, bank: int) -> Dict[str, np.ndarray]:
        sl = self.bank_slice(bank)
        out = {k: getattr(self, k)[sl] for k in self.BANK_FIELDS}
        if self.v3_compat:
            for k in self.V3_FIELDS:
                out[k] = getattr(self, k)[sl]
        return out

    # ------------------------------------------------------------------ control
    def set_curriculum(self, close_snap_prob: float = 0.20, close_synth_prob: float = 0.15,
                       cap750_prob: float = 0.75, contempt_c: float = 0.0) -> None:
        self.wait()
        self.lib.v4_g4_pool_set_curriculum(
            self._handle, ctypes.c_float(close_snap_prob), ctypes.c_float(close_synth_prob),
            ctypes.c_float(cap750_prob), ctypes.c_float(contempt_c),
        )

    def reset(self, master_seed: int = 42):
        self.wait()
        self.lib.v4_g4_pool_reset_all(
            self._handle, int(master_seed),
            _ptr(self.self_obs, ctypes.c_float), _ptr(self.bul_obs, ctypes.c_float), _ptr(self.bul_mask, ctypes.c_float),
            _ptr(self.is_natural, ctypes.c_uint8), _ptr(self.poses, ctypes.c_float),
            _ptr(self.v3_self, ctypes.c_float), _ptr(self.v3_bul, ctypes.c_float), _ptr(self.v3_mask, ctypes.c_float),
        )
        self.dones[:] = 0
        self.truncs[:] = 0
        self.rewards[:] = 0.0
        self.died_mask[:] = 0
        return self.self_obs, self.bul_obs, self.bul_mask, self.is_natural

    def step_bank_async(self, bank: int, actions: np.ndarray) -> None:
        """Launch an async step of one bank. ``actions``: [bank_size, 2] int32 (bank-local)."""
        if self._inflight is not None:
            raise RuntimeError(f"bank {self._inflight} still in flight; call wait() first")
        s, e = self.bank_ranges[bank]
        acts = self._actions[s:e]
        if actions.shape != acts.shape:
            raise ValueError(f"Expected actions shape {acts.shape}, got {actions.shape}")
        np.copyto(acts, actions, casting="unsafe")
        v = self.bank_view(bank)
        self.lib.v4_g4_pool_step_range_async(
            self._handle, int(s), int(e), _ptr(acts, ctypes.c_int32),
            _ptr(v["self_obs"], ctypes.c_float), _ptr(v["bul_obs"], ctypes.c_float), _ptr(v["bul_mask"], ctypes.c_float),
            _ptr(v["rewards"], ctypes.c_float), _ptr(v["dones"], ctypes.c_uint8), _ptr(v["truncs"], ctypes.c_uint8),
            _ptr(v["winners"], ctypes.c_int32), _ptr(v["is_natural"], ctypes.c_uint8), _ptr(v["died_mask"], ctypes.c_uint8),
            _ptr(v["poses"], ctypes.c_float),
            _ptr(v.get("v3_self"), ctypes.c_float), _ptr(v.get("v3_bul"), ctypes.c_float), _ptr(v.get("v3_mask"), ctypes.c_float),
        )
        self._inflight = int(bank)

    def wait(self) -> Optional[int]:
        """Block until the in-flight bank (if any) finishes. Returns that bank index (or None)."""
        b = self._inflight
        if b is not None and getattr(self, "_handle", None):
            self.lib.v4_g4_pool_wait(self._handle)
        self._inflight = None
        return b

    def step(self, actions: np.ndarray):
        if actions.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions shape {(self.num_envs, 2)}, got {actions.shape}")
        self.wait()
        np.copyto(self._actions, actions, casting="unsafe")
        self.lib.v4_g4_pool_step(
            self._handle, _ptr(self._actions, ctypes.c_int32),
            _ptr(self.self_obs, ctypes.c_float), _ptr(self.bul_obs, ctypes.c_float), _ptr(self.bul_mask, ctypes.c_float),
            _ptr(self.rewards, ctypes.c_float), _ptr(self.dones, ctypes.c_uint8), _ptr(self.truncs, ctypes.c_uint8),
            _ptr(self.winners, ctypes.c_int32), _ptr(self.is_natural, ctypes.c_uint8), _ptr(self.died_mask, ctypes.c_uint8),
            _ptr(self.poses, ctypes.c_float),
            _ptr(self.v3_self, ctypes.c_float), _ptr(self.v3_bul, ctypes.c_float), _ptr(self.v3_mask, ctypes.c_float),
        )
        return (self.self_obs, self.bul_obs, self.bul_mask, self.rewards, self.dones, self.truncs,
                self.winners, self.is_natural, self.died_mask)

    def scripted_actions_range(self, seat: int, bot_kind: int, start: int, end: int) -> np.ndarray:
        start = max(0, min(int(start), self.num_envs))
        end = max(start, min(int(end), self.num_envs))
        out = np.empty((end - start,), dtype=np.int32)
        if end > start:
            self.lib.v4_g4_pool_scripted_actions_range(
                self._handle, int(seat), int(bot_kind), start, end, _ptr(out, ctypes.c_int32)
            )
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            try:
                self.wait()
            finally:
                self.lib.v4_g4_pool_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CppG4Net:
    """C++ V4NET004 runtime (quant_mode 0 = FP32, 1 = INT8 AVX-VNNI) for cross-language parity."""

    def __init__(self, weights_path: Path | str, quant_mode: int = 0, dll_path: Path | str | None = None) -> None:
        self.lib = _load_v4_dll(dll_path)
        self.path = Path(weights_path)
        with self.path.open("rb") as f:
            magic = f.read(8)
            hdr = np.frombuffer(f.read(64), dtype="<i4")
        if magic != b"V4NET004":
            raise ValueError(f"{weights_path}: bad magic {magic!r}")
        self.hidden_dim = int(hdr[7])
        self.quant_mode = int(quant_mode)
        self._handle = self.lib.v4_g4_net_load(str(self.path).encode("utf-8"), self.quant_mode)
        if not self._handle:
            raise RuntimeError(f"v4_g4_net_load failed for {weights_path}")

    def forward_batch(self, self_obs: np.ndarray, bul_obs: np.ndarray, bul_mask: np.ndarray, want_emb: bool = True):
        s = np.ascontiguousarray(self_obs, dtype=np.float32).reshape(-1, G4_SELF_DIM)
        b = np.ascontiguousarray(bul_obs, dtype=np.float32).reshape(-1, G4_MAX_BULLETS, G4_BULLET_DIM)
        m = np.ascontiguousarray(bul_mask, dtype=np.float32).reshape(-1, G4_MAX_BULLETS)
        B = s.shape[0]
        logits = np.empty((B, G4_NUM_ACTIONS), dtype=np.float32)
        wdl = np.empty((B, G4_WDL_DIM), dtype=np.float32)
        legacy = np.empty((B,), dtype=np.float32)
        emb = np.empty((B, self.hidden_dim), dtype=np.float32) if want_emb else None
        self.lib.v4_g4_net_forward_batch(
            self._handle, int(B), _ptr(s, ctypes.c_float), _ptr(b, ctypes.c_float), _ptr(m, ctypes.c_float),
            _ptr(logits, ctypes.c_float), _ptr(wdl, ctypes.c_float), _ptr(legacy, ctypes.c_float), _ptr(emb, ctypes.c_float),
        )
        return logits, wdl, legacy, emb

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.v4_g4_net_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
