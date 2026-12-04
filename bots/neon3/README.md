# Neon 3 (Gen 4 · `V4-Hydra-SimBa` + `M2-H`)

A from-scratch, strictly pure-self-play neural policy and `< 20 ms` simultaneous-move search bot for Killfield / Tank Trouble.

> **Zero External Leakage**: Trained 100% via self-play against our own historical league. Zero contact with `Hybrid`, `Hybrid Night2`, `Anchor V3`, `Prism 2`, `C9`, or `Parallax 2–4` during training, distillation, feature tuning, or hyperparameter selection. All external results below are strictly blind evaluations.

---

## 1. Highlights & Blind Benchmark Results

Evaluated under the official **750-frame + 75-frame settling grace** ruleset, **100 paired maps (200 games per opponent, 2,800 games total)**, raw logs in [`benchmarks/blind_tournament_750.jsonl`](benchmarks/blind_tournament_750.jsonl).

### 1.1 Pure Neural Network (`Gen4_Pure`, 0 search, ~0.36–1.1 ms/frame)

Total across 8 external bots (**1,600 games**): **`1,404W – 99L – 97D` (`90.78%` score rate, `KeepWin = 97.9%`)**.

| Opponent | Games | W – L – D | Score Rate (95% CI) | Net Rate | First-Kill (W:L:D) | KeepWin% | Timeouts | Elo Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid** | 200 | 192 – 5 – 3 | **96.75%** `[94.25, 98.75]` | +93.5% | 193 : 6 : 1 | 99.48% | 0 | **+589.5** |
| **Hybrid Night2** | 200 | 187 – 8 – 5 | **94.75%** `[91.50, 97.50]` | +89.5% | 189 : 9 : 0 | 98.94% | 2 | **+502.6** |
| **Anchor V3** | 200 | 183 – 8 – 9 | **93.75%** `[90.50, 96.50]` | +87.5% | 185 : 12 : 1 | 98.92% | 2 | **+470.4** |
| **Prism 2** | 200 | 172 – 13 – 15 | **89.75%** `[86.00, 93.50]` | +79.5% | 178 : 19 : 3 | 96.63% | 0 | **+376.9** |
| **C9** | 200 | 163 – 17 – 20 | **86.50%** `[82.50, 90.50]` | +73.0% | 166 : 34 : 0 | 98.19% | 0 | **+322.7** |
| **Parallax 2** | 200 | 172 – 18 – 10 | **88.50%** `[84.50, 92.25]` | +77.0% | 175 : 25 : 0 | 98.29% | 0 | **+354.5** |
| **Parallax 3** | 200 | 165 – 13 – 22 | **88.00%** `[84.25, 91.50]` | +76.0% | 172 : 22 : 1 | 95.93% | 5 | **+346.1** |
| **Parallax 4** | 200 | 170 – 17 – 13 | **88.25%** `[84.25, 92.00]` | +76.5% | 175 : 24 : 1 | 97.14% | 0 | **+350.3** |

### 1.2 With `< 20 ms` Simultaneous-Move Search (`Gen4_M2H` + `ValCal`, `margin=0.08, priorC=0.06`)

Total across Top-6 external bots (**1,200 games**): **`1,050W – 73L – 77D` (`90.71%` score rate)**.

| Opponent | Games | W – L – D | Score Rate (95% CI) | Net Rate | First-Kill (W:L:D) | KeepWin% | Timeouts | Elo Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Anchor V3** | 200 | 188 – 7 – 5 | **95.25%** `[92.50, 97.75]` | +90.5% | 190 : 9 : 0 | 98.95% | 1 | **+520.9** |
| **Prism 2** | 200 | 189 – 5 – 6 | **96.00%** `[93.50, 98.25]` | +92.0% | 191 : 9 : 0 | 98.95% | 0 | **+552.1** |
| **C9** | 200 | 160 – 20 – 20 | **85.00%** `[81.00, 89.00]` | +70.0% | 162 : 36 : 2 | 98.77% | 0 | **+301.3** |
| **Parallax 2** | 200 | 175 – 15 – 10 | **90.00%** `[86.25, 93.50]` | +80.0% | 181 : 19 : 0 | 96.69% | 0 | **+381.7** |
| **Parallax 3** | 200 | 166 – 15 – 19 | **87.75%** `[83.25, 91.75]` | +75.5% | 173 : 22 : 0 | 95.95% | 5 | **+342.0** |
| **Parallax 4** | 200 | 172 – 11 – 17 | **90.25%** `[86.50, 93.75]` | +80.5% | 177 : 21 : 2 | 97.18% | 0 | **+386.6** |

### 1.3 Internal Generational Progression & Latency Certification

- **Neon 1** (`V2 480M`, 334K params, 0.10 ms pure) → **Neon 1.5** (`V3 1.3B`, 493K params, 0.16 ms pure) → **Neon 2** (`V3.5 3×512 1.0B`, 1.77M params) → **Neon 3** (`Gen4 V4-Hydra-SimBa 2.2B`, 3.47M params):
  - `Gen4_Pure` vs `Neon 2 (V3.5 3×512 @ 1.0B)`: **73.6%** (`229W – 40L – 131D`, **+178 Elo**, 400 games).
  - `Gen4_Pure` vs `Neon 1.5 (V3-1.3B Pure)`: **71.33%** (**+158.4 Elo**, 300 games).
  - `Gen4_Pure` vs `Neon 2 + 12 ms M2-F Search`: **64.75%** (**+105.6 Elo**, 200 games).
  - `Gen4_M2H` vs `Gen4_Pure`: **56.00%** (**+41.9 Elo**, Hydra-only, 200 games).
- **Hard `< 20 ms` Single-Core Latency Certification** ([`benchmarks/gate_g3_cert_fixed.txt`](benchmarks/gate_g3_cert_fixed.txt), Intel i9-13900HX pinned P-core + 16-thread background load, 10,000 frames):
  - Hydra-only: `P50 = 16.088 ms`, `P99 = 16.314 ms`, `MAX = 17.710 ms`, **`0 / 5,000 ≥ 20 ms`**.
  - Hydra + FastRoll: `P50 = 16.065 ms`, `P99 = 16.315 ms`, `MAX = 16.468 ms`, **`0 / 5,000 ≥ 20 ms`**.

---

## 2. Architecture (`V4-Hydra-SimBa` + Schema V4)

Full design specification: [`docs/GEN4_ULTIMATE_BLUEPRINT.md`](docs/GEN4_ULTIMATE_BLUEPRINT.md) and [`docs/GEN4_ABI_SPEC.md`](docs/GEN4_ABI_SPEC.md).

### 2.1 Observation Space (`Schema V4`: 272 Self + 10 × 28 Bullets, Strictly Public)

Instead of a raw world-aligned maze CNN (which breaks continuous 36-heading rotational equivariance and loses sub-cell geometry), Schema V4 encodes exact rotation- and mirror-equivariant geometric, ballistic, and topological descriptors computed in a single unified C++ pass (~95 µs dual-seat at 10 bullets):

- **Kinematics & Streak (`[0..27]`)**: Ego-frame cell offset, velocity, angular delta, ammo count, trigger latch, move streak, and relative opponent pose/heading/velocity.
- **Global Maze Topology (`[28..53]`)**: `O(1)` lookup from precomputed `MazeCache` — BFS distance, detour ratio, 1st/2nd/3rd BFS steps, reverse BFS step, cell degrees, dead-end depths, Voronoi territory control, chokepoint/bridge flag, alternate flank detour, and 1-step LOS-breaking cover vectors.
- **Dual Local Geometry (`[54..111]`)**: Own 16 wall rays + Opponent 8 wall rays + Own `5×5` continuous thick-wall clearance + Opponent `3×3` continuous wall clearance.
- **Close + Wide Bank-Shot Aim Probes (`[135..193]`)**: Straight `0°` 60-tick probes (both seats), close `±10/20/30°` 30-tick probes, and wide `±40..90°` 40-tick corner bank-shot summaries (best self-safe left/right bounce shots and enemy bank threats).
- **Escape, Arc-Dodge & Checkmate Probes (`[194..241]`)**: `dodge_9` (18t), `dodge_arc_8` (30t realistic turn-then-straight arcs fixing the spinning-donut flaw), `threat_dodge_9`, `fire_self_trap_9`, `opp_dodge_9`, and `opp_checkmate_if_fire_4`.
- **Ammo Cadence & Multi-Scale Public History (`[242..271]`)**: Bullet lifetimes, bounced counts, shots in last 30t, and `k ∈ {3, 7, 15}` pose/velocity/jerk history.
- **Bullet Tokens (`10 × 28`)**: Own-centric & opponent-centric CPA positions/velocities, bounce counts, time to next wall bounce, and radial closing speed.

### 2.2 Neural Network (`V4-Hydra-SimBa`, 3.47M params, `H = 512`)

1. **Frozen Symmetric `ObsNorm`**: Computed in FP64 over 1M self-play frames, symmetrized under the exact algebraic mirror permutation `M`, and folded directly into `in_fc`.
2. **4-Head Tank-Conditioned Bullet Attention Sink (`96` hidden, FP32)**: 2-layer `SCReLU` bullet encoder + 4-head cross-attention queried by `self_obs` with a learnable null attention sink (eliminates mean-pooling dilution when harmless bullets outnumber lethal threats) concatenated with max-pool → `192` dims.
3. **Semi-Decoupled Dual-Tower Hyperspherical Residual Trunk**:
   - **Shared Stem (`2 × 512`)** → forks into **Policy Tower (`2 × 512`)** (`pol: 512 → 18`) and **Value Tower (`2 × 512`)** (`val_wdl: 512 → 3` + training-only auxiliary heads: `6/12/24/48`-tick death probabilities, opponent action CE, 6-tick opponent pose delta).
   - Every residual block uses **SimBaV2 Hyperspherical LERP + Stockfish-style `SCReLU` (`clamp(x, 0, 1)^2`)**:
     $$a = \operatorname{clamp}(s_1 \odot (W_1 x + b_1), 0, 1)^2, \quad u = \mathcal{N}(W_2 a + b_2), \quad x' = \mathcal{N}(x + \alpha \odot (u - x))$$
   - Pure-policy inference skips the Value Tower (only **2.41M** active params, ~0.36 ms in WebAssembly SIMD FP16, ~0.25 ms in native AVX-VNNI INT8).
4. **Search Companions**:
   - **`V4-FastRoll` (`579K` params, `3 × 256` Hyperspherical-`SCReLU`)**: Distilled rollout student (`94.19%` top-1 match, `KL = 0.0236`, ~56 µs/eval).
   - **`M2-H` Simultaneous-Move Search** (`cpp/include/v4/g4_search_m2h.hpp`): 3-stage funnel + `SettlingWitnessV2` exact bullet-survival verifier + prior-regularized QRE Nash solver (`margin = 0.08, priorC = 0.06`) that only overrides the neural policy on verified tactical blunders or forced kills.

---

## 3. Training Methodology (2.2B Joint Frames)

Complete training pipeline in [`train/run_g4_cloud_pipeline.sh`](train/run_g4_cloud_pipeline.sh) and [`train/train_v4_ppg.py`](train/train_v4_ppg.py):

1. **High-Throughput Double-Buffered Async `VecEnvV4`**: 4,096 environments split into 2 banks of 2,048 with lock-free thread-local snapshot rings, unified single-pass ballistics, and `torch.compile` static-shape CUDA graphs (150k–220k joint frames/sec on 64-core CPU + RTX 4090).
2. **Online Kickstarting (`0 → 120M` joint frames)**: Transfers skill from our own frozen `V3.5 3×512` teacher into the clean Gen 4 architecture via DAgger warmup (`0 → 20M`) followed by annealed soft-KL + WDL distillation (`20M → 120M`), cutting the umbilical cord at `120M`.
3. **Phasic Policy Gradient (PPG) + Exact Algebraic GPU Mirror Augmentation**:
   - **Policy Phase** (`16` updates): PPO (`clip=0.2, target_kl=0.015`, EMAgnet anchor, Calm-Gated Discrete CAPS anti-jitter regularization).
   - **Auxiliary Value & Representation Phase** (every `16` updates): 6 epochs calibrating the Value Tower + auxiliary heads on full-episode `γ=1.0` Monte Carlo + `λ=0.95` WDL targets (Policy Tower frozen), followed by 2 epochs of KL-anchored representation distillation (`β_clone = 1.5`) into the Shared Stem.
   - **GPU Mirror Augmentation**: Exact algebraic reflection `(PERM_SELF, SIGN_SELF, PERM_BUL, SIGN_BUL, PERM_ACT)` applied on GPU in `< 0.1 ms` for exact left/right symmetry and 2× effective data.
4. **5-Tier Self-Play League**:
   - `45%` Main zero-sum self-play (`contempt = 0.0`)
   - `30%` PFSP historical snapshot pool
   - `10%` Main Exploiter (zero-sum)
   - `10%` Aggressive / Close-Pressure Exploiter (`draw = -0.30` on exploiter seat only — also yields the standalone **Neon 3 Aggressive** variant)
   - `5%` Diversity floor (`3%` scripted `bot_kind=2` + `2%` high-temperature past EMA)
   - `35%` close-start curriculum (`20%` lock-free combat snapshots + `15%` synthetic BFS `1–4` starts).
5. **Post-Training Quantization, Soup & Zero-Drift Value Calibration (`2.0B → 2.2B`)**:
   - **200M W8A8 QAT-INT8** fine-tune (`argmax = 98.75%`, `KL = 0.000846`, `val_MAE = 0.00675`).
   - **4-Way EMA Checkpoint Soup** (`2099M / 2146M / 2170M / 2200M`).
   - **40K-Game Zero-Drift `ValCal`** (`4.92M` records, `WDL CE 0.8269 → 0.6608`, `ECE 0.1168 → 0.0070`, `policy_drift = 0.0000`).

---

## 4. Repository Layout

```text
bots/neon3/
├── README.md                        # This overview (architecture, training, benchmarks)
├── docs/
│   ├── GEN4_ULTIMATE_BLUEPRINT.md   # Full master architecture & training specification
│   └── GEN4_ABI_SPEC.md             # Exact Schema V4 & binary weight ABI
├── benchmarks/
│   ├── blind_tournament_750.jsonl   # Raw 2,800-game blind evaluation log
│   ├── gate_g3_cert_fixed.txt       # 10,000-frame <20ms latency certification
│   └── MANIFEST.json                # Champion training metrics & weight SHA-256s
├── cpp/
│   ├── include/tt/                  # Exact Tank Trouble physics headers
│   ├── include/v4/                  # Schema V4 features, Hydra runtime, M2-H search, VecEnvV4
│   ├── src/                         # AVX2/AVX-VNNI kernels, serve_v4_g4, collectors, tests
│   ├── build_g4_linux.sh            # Linux GCC/Clang build script
│   └── build_g4_win.ps1             # Windows MinGW build script
├── web/
│   ├── v4_bridge.cpp                # Zero-shadow-simulator WASM bridge reading live kf_engine.wasm
│   └── v4bot.js                     # Browser ES module loader (with TAS snapshot support)
├── weights/
│   ├── g4_hydra_valcal.v4net4       # Champion Neon 3 weights (13.86 MB, ValCal + 4-way EMA Soup)
│   ├── g4_expl_agg_bonus.v4net4     # Neon 3 Aggressive variant weights (13.86 MB)
│   ├── g4_fastroll.v4net4           # V4-FastRoll 579K distilled search student (2.32 MB)
│   └── g4_qhead.v4qmat              # Anti-symmetric low-rank 18×18 Q-head (1.26 MB)
└── train/
    ├── train_v4_ppg.py              # Full PPO + PPG + League + QAT training loop
    ├── models_v4.py                 # V4-Hydra-SimBa PyTorch model & V4NET004 exporter
    ├── mirror_v4.py                 # Exact algebraic Schema V4 mirror permutation
    ├── env_bridge_v4.py             # Python ctypes bridge to VecEnvV4
    ├── parity_check_v4.py           # PyTorch <-> C++ numerical parity verifier
    ├── train_g4_valcal.py           # Zero-drift WDL value calibration
    ├── train_g4_fastroll.py         # V4-FastRoll 579K student distillation
    ├── train_g4_qhead.py            # Anti-symmetric bilinear Q-head trainer
    ├── run_g4_cloud_pipeline.sh     # End-to-end cloud training commands
    └── v4_py_tests.py / v4_phase3_tests.py
```

## 5. Building Locally

```bash
# Linux (builds libtt_vec_env_g4.so, serve-v4-g4, g4_m0_tests, g4_m2h_tests)
cd bots/neon3/cpp && bash build_g4_linux.sh
```

```powershell
# Windows (MinGW GCC)
cd bots\neon3\cpp
.\build_g4_win.ps1
```
