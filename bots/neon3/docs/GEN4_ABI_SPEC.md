# Tank Trouble Gen 4 (`V4-Hydra-SimBa` / Schema V4) — Bit-Exact ABI & Math Contract

> **Purpose**: Single source of truth binding C++ (`v4_schema.hpp`, `v4_features.hpp`, `v4_vec_env.hpp`, `v4_c_api.hpp`, `v4_vec_env_lib.cpp`, `v4_nn_runtime.hpp`, `v4_nn_kernels.cpp`) and Python (`env_bridge_v4.py`, `mirror_v4.py`, `models_v4.py`, `train_v4_ppg.py`). Both tracks MUST match every constant, index, mirror permutation, formula, and byte layout below bit-for-bit.
>
> **Protected Legacy Binaries (NEVER MODIFY OR OVERWRITE)**:
> `tt_vec_env.dll`, `tt_vec_env_v3.dll`, `nn_kernels.o`, `v3_nn_kernels.o`, `leaf_kernels.o`, `serve-v4.exe`, `serve-v4-m2d.exe`, `serve-v4-v3.exe`, and all existing V2/V3/V3.5 headers/sources (do NOT edit existing V2/V3/V3.5 files; all Gen 4 code lives in new `g4_*` / `v4_*` files!).
>
> **Naming Guard**: `schema.hpp` already defines `V4_SCHEMA_VERSION = 2` in `namespace v4`. Therefore ALL Gen 4 C++ constants/types MUST use the **`G4_`** / **`G4`** prefix (`G4_SCHEMA_VERSION = 4`, `G4_SELF_DIM = 272`, `G4Net`, `G4VecEnv`, `v4_g4_*` C API) inside `namespace v4`!

---

## 1. Schema V4 Constants (`v4_schema.hpp`)

```cpp
inline constexpr int G4_SCHEMA_VERSION   = 4;
inline constexpr int G4_SELF_DIM         = 272;
inline constexpr int G4_MAX_BULLETS      = 10;
inline constexpr int G4_BULLET_DIM       = 28;
inline constexpr int G4_BULLET_HIDDEN    = 96;
inline constexpr int G4_ATTN_HEADS       = 4;   // head_dim = 24, scale = 1/sqrt(24)
inline constexpr int G4_NUM_ACTIONS      = 18;
inline constexpr int G4_DEFAULT_HIDDEN   = 512;
inline constexpr int G4_DEFAULT_STEM     = 2;
inline constexpr int G4_DEFAULT_POLICY   = 2;
inline constexpr int G4_DEFAULT_VALUE    = 2;
inline constexpr int G4_WDL_DIM          = 3;
inline constexpr int G4_NET_INPUT        = G4_SELF_DIM + 2 * G4_BULLET_HIDDEN; // 464
inline constexpr int G4_QUANT_GROUP      = 128;
inline constexpr int G4_DEFAULT_ACTIVE_CAP = 750;
inline constexpr char G4_NET_MAGIC[]     = "V4NET004";
inline constexpr char G4_QMAT_MAGIC[]    = "V4QMAT02";
```

`v4_g4_get_constants(int32_t out[12])` MUST write:
`{4, 272, 10, 28, 96, 4, 18, 512, 2, 2, 2, 3}`.

---

## 2. Exact Self Feature Vector (`self_obs[0..271]`) & Algebraic Mirror Map `M`

Coordinate convention (matching `features.hpp`):
- `Ego(rot)`: `fwd = {sin(rot*deg), -cos(rot*deg)}`, `right = {-fwd.y, fwd.x}`.
- `project(v) = {dot(v, fwd), dot(v, right)}`.
- Rotation increases clockwise (`+10°` = right turn, `-10°` = left turn).
- Action encoding: `action = (throttle + 1)*6 + (turn + 1)*2 + fire` (`throttle ∈ {-1,0,+1}`, `turn ∈ {-1,0,+1}`, `fire ∈ {0,1}`).
- **Mirror Action Permutation `PERM_ACT[18]`** (`turn → -turn`):
  `[4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, 16, 17, 14, 15, 12, 13]`
- **Mirror Move-9 Permutation `PERM_MOV9[9]`** (for `m = 0..8`, `action = m*2`):
  `[2, 1, 0, 5, 4, 3, 8, 7, 6]`
- **Mirror `dodge_arc_8` Permutation**:
  `[0, 1, 3, 2, 5, 4, 7, 6]`

Under mirror reflection `M` (`self_m[i] = SIGN_SELF[i] * self[PERM_SELF[i]]`, involutive `M(M(x)) == x`):

### Block 0: Own State & Streak `[0, 14)` (14 dims)
| Idx | Formula | `PERM` | `SIGN` |
|---:|---|---:|---:|
| 0 | `ego.project(here - center(src)).x / scale` | 0 | +1 |
| 1 | `ego.project(here - center(src)).y / scale` | 1 | -1 |
| 2 | `has_prev ? ego.project(here - prev_own).x / v_f : 0` | 2 | +1 |
| 3 | `has_prev ? ego.project(here - prev_own).y / v_f : 0` | 3 | -1 |
| 4 | `has_prev ? norm(own.rot - prev_own.rot) / 10.0 : 0` | 4 | -1 |
| 5 | `float(has_prev)` | 5 | +1 |
| 6 | `(5 - own.bullets_fired) / 5.0` | 6 | +1 |
| 7 | `own_latch_known ? float(own_trigger_released) : 0.0` | 7 | +1 |
| 8 | `float(own.alive)` | 8 | +1 |
| 9 | `own_last_action_known ? float(last_act / 6 - 1) : 0.0` | 9 | +1 |
| 10 | `own_last_action_known ? float((last_act % 6) / 2 - 1) : 0.0` | 10 | -1 |
| 11 | `own_last_action_known ? float(last_act & 1) : 0.0` | 11 | +1 |
| 12 | `own_last_action_known ? min(own_move_streak, 16) / 16.0 : 0.0` | 12 | +1 |
| 13 | `has_prev ? min(2.0, hypot(here - prev_own) / v_f) : 0.0` | 13 | +1 |

*(Note: `own_move_streak` starts at `0` on reset; when `delivered` is valid, if `delivered / 2 == prev_move` increment up to `16`, else set to `1`. Mask `[9..12]` to `0` if `!own_last_action_known`.)*

### Block 1: Opponent State `[14, 28)` (14 dims)
| Idx | Formula | `PERM` | `SIGN` |
|---:|---|---:|---:|
| 14 | `ego.project(there - here).x / (6 * scale)` | 14 | +1 |
| 15 | `ego.project(there - here).y / (6 * scale)` | 15 | -1 |
| 16 | `dist / (6 * scale)` | 16 | +1 |
| 17 | `rel_ego.x * inv_dist` | 17 | +1 |
| 18 | `rel_ego.y * inv_dist` | 18 | -1 |
| 19 | `cos(norm(opp.rot - own.rot) * deg)` | 19 | +1 |
| 20 | `sin(norm(opp.rot - own.rot) * deg)` | 20 | -1 |
| 21 | `-dot(enemy_ego.fwd, rel_world) * inv_dist` | 21 | +1 |
| 22 | `has_prev ? ego.project(there - prev_opp).x / v_f : 0` | 22 | +1 |
| 23 | `has_prev ? ego.project(there - prev_opp).y / v_f : 0` | 23 | -1 |
| 24 | `has_prev ? norm(opp.rot - prev_opp.rot) / 10.0 : 0` | 24 | -1 |
| 25 | `(5 - opp.bullets_fired) / 5.0` | 25 | +1 |
| 26 | `float(opp_fired_last_frame)` | 26 | +1 |
| 27 | `float(opp.alive)` | 27 | +1 |

### Block 2: Topology, Flanks & Cover `[28, 54)` (26 dims)
| Idx | Formula | `PERM` | `SIGN` |
|---:|---|---:|---:|
| 28 | `bfs >= 0 ? bfs / 24.0 : -1.0` | 28 | +1 |
| 29 | `bfs >= 0 ? clamp(bfs / max(dist / scale, 0.5) - 1.0, -1.0, 6.0) : 0.0` | 29 | +1 |
| 30 | `ego.project(nav1.direction).x` | 30 | +1 |
| 31 | `ego.project(nav1.direction).y` | 31 | -1 |
| 32 | `nav1.exits / 4.0` | 32 | +1 |
| 33 | `ego.project(nav2).x` | 33 | +1 |
| 34 | `ego.project(nav2).y` | 34 | -1 |
| 35 | `ego.project(nav3).x` *(average `second_step(nb, dst)` over all shortest-step neighbors `nb` of `src`; `{0,0}` if `bfs <= 2`)* | 35 | +1 |
| 36 | `ego.project(nav3).y` | 36 | -1 |
| 37 | `ego.project(rev_nav1.direction).x` | 37 | +1 |
| 38 | `ego.project(rev_nav1.direction).y` | 38 | -1 |
| 39 | `cell_degree[src] / 4.0` | 39 | +1 |
| 40 | `cell_degree[dst] / 4.0` | 40 | +1 |
| 41 | `deadend_depth[src] / 6.0` | 41 | +1 |
| 42 | `deadend_depth[dst] / 6.0` | 42 | +1 |
| 43 | `voronoi_own_frac` (`count(bfs[src][c] >= 0 && bfs[src][c] < bfs[dst][c]) / max(1, reachable_count)`) | 43 | +1 |
| 44 | `voronoi_opp_frac` (`count(bfs[dst][c] >= 0 && bfs[dst][c] < bfs[src][c]) / max(1, reachable_count)`) | 44 | +1 |
| 45 | `is_bridge_chokepoint` (`1.0` if `bfs > 0 && nav1.exits == 1` and that unique shortest-step edge `(src, nb)` is a Tarjan bridge, else `0.0`) | 45 | +1 |
| 46 | `alt_flank_detour` (`0.0` if `bfs <= 0 || nav1.exits >= 2`; `1.0` if `is_bridge_chokepoint`; else bounded BFS `src→dst` forbidding unique shortest edge `(src, u1)` up to `bfs + 12`, returning `min(1.0, (d_alt - bfs) / 12.0)` or `1.0` if unreached) | 46 | +1 |
| 47 | `own_cover_1step_has` (`1.0` if `own.alive && opp.alive` and ≥1 open neighbor `nb` of `src` has `!muzzle_los(maze, center(nb), there)`, else `0.0`) | 47 | +1 |
| 48 | `own_cover_1step_dx_ego` (average unit direction from `src` to all such cover neighbors, projected to `ego.fwd`; `0` if none) | 48 | +1 |
| 49 | `own_cover_1step_dy_ego` (same, projected to `ego.right`) | 49 | -1 |
| 50 | `opp_has_cover_1step` (`1.0` if `own.alive && opp.alive` and ≥1 open neighbor `nb` of `dst` has `!muzzle_los(maze, center(nb), here)`, else `0.0`) | 50 | +1 |
| 51 | `float(muzzle_los(maze, from, there))` | 51 | +1 |
| 52 | `float(!walls.hit(from.x, from.y))` | 52 | +1 |
| 53 | `float(straight_shot(frame, maze, seat, from))` | 53 | +1 |

### Block 3: Dual Wall Rays `[54, 78)` (24 dims)
- `[54..69]` (16 dims): Own 16 wall rays (`4.0 * scale` limit, clockwise from own nose `0, 22.5°, ..., 337.5°`).
  - `PERM[54 + r] = 54 + ((16 - r) % 16)`, `SIGN = +1`.
- `[70..77]` (8 dims): Opp 8 wall rays (`4.0 * scale` limit, clockwise from opp nose `0, 45°, ..., 315°`; `0.0` if `!opp.alive`).
  - `PERM[70 + r] = 70 + ((8 - r) % 8)`, `SIGN = +1`.

### Block 4: Dual Wall-Clearance Grids `[78, 112)` (34 dims)
*(Compute via `best_sq`, single `std::sqrt` at end; radius = `0.25 * scale`, step = `0.5 * scale`.)*
- `[78..102]` (25 dims): Own `5×5` grid (`i ∈ [-2..2]` fwd, `j ∈ [-2..2]` right, idx `78 + 5*(i+2) + (j+2)`).
  - `PERM[78 + 5*(i+2) + (j+2)] = 78 + 5*(i+2) + (4 - (j+2))`, `SIGN = +1`.
- `[103..111]` (9 dims): Opp `3×3` grid in `enemy_ego` (`i ∈ [-1..1]` opp_fwd, `j ∈ [-1..1]` opp_right, idx `103 + 3*(i+1) + (j+1)`; `0.0` if `!opp.alive`).
  - `PERM[103 + 3*(i+1) + (j+1)] = 103 + 3*(i+1) + (2 - (j+1))`, `SIGN = +1`.

### Block 5: Arena, Clock & Threat Summary `[112, 135)` (23 dims)
| Idx | Formula | `PERM` | `SIGN` |
|---:|---|---:|---:|
| 112 | `boundary_distance(fwd) / (12 * scale)` | 112 | +1 |
| 113 | `boundary_distance(-fwd) / (12 * scale)` | 113 | +1 |
| 114 | `boundary_distance(right) / (12 * scale)` | 115 | +1 |
| 115 | `boundary_distance(-right) / (12 * scale)` | 114 | +1 |
| 116 | `frame.w / 12.0` | 116 | +1 |
| 117 | `frame.h / 10.0` | 117 | +1 |
| 118 | `scale / 100.0` | 118 | +1 |
| 119 | `20.0 / max(1, frame.reachable_count)` | 119 | +1 |
| 120 | `clamp((frame.max_frames - active_ticks) / 900.0, 0.0, 1.0)` | 120 | +1 |
| 121 | `min(1.0, double(active_ticks) / frame.max_frames)` | 121 | +1 |
| 122 | `frame.max_frames / 900.0` | 122 | +1 |
| 123 | `tracker.contempt_c` | 123 | +1 |
| 124 | `float(settling && (!settling_known || death_age < 75))` | 124 | +1 |
| 125 | `float(settling_known)` | 125 | +1 |
| 126 | `settling_known ? (75 - min(75, death_age)) / 75.0 : 0.0` | 126 | +1 |
| 127 | `float(tracker.own_last_action_known)` | 127 | +1 |
| 128 | `float(tracker.own_latch_known)` | 128 | +1 |
| 129 | `frame.bullet_count / 10.0` | 129 | +1 |
| 130 | `threats_own / 5.0` | 130 | +1 |
| 131 | `closest[seat].time_feature()` | 131 | +1 |
| 132 | `closest[seat].distance_feature(scale)` | 132 | +1 |
| 133 | `closest[1-seat].time_feature()` | 133 | +1 |
| 134 | `closest[1-seat].distance_feature(scale)` | 134 | +1 |

### Block 6: Close + Wide Bank-Shot Aim Probes `[135, 194)` (59 dims)
- `[135..140]` (6 dims): Own `0°` 60t (`hits_target, target_frame/60, min(sqrt(d2)/s, 2.0), min(bnc,3)/3, hits_shooter, shooter_frame/60`). `PERM = id, SIGN = +1`.
- `[141..145]` (5 dims): Opp `0°` 60t (`hits_target, target_frame/60, min(sqrt(d2)/s, 2.0), min(bnc,3)/3, muzzle_clear`). `PERM = id, SIGN = +1`.
- `[146..163]` (18 dims): Own close 6-angle `{-30, -20, -10, +10, +20, +30}` (`H = 30t`, gate `dist < 4.0 * scale`), 3 floats each: `[hits_opp, first_opp ? first_opp / 30.0 : 1.0, self_hit]`.
  - Mirror: angle `k ∈ {0..5}` swaps with `5 - k` (`PERM[146 + 3k + c] = 146 + 3*(5-k) + c`, `SIGN = +1`).
- `[164..175]` (12 dims): Opp close 6-angle `{-30, -20, -10, +10, +20, +30}` (`H = 30t`, gate `dist < 4.0 * scale`), 2 floats each: `[hits_own, first_own ? first_own / 30.0 : 1.0]`.
  - Mirror: angle `k ∈ {0..5}` swaps with `5 - k` (`PERM[164 + 2k + c] = 164 + 2*(5-k) + c`, `SIGN = +1`).
- `[176..185]` (10 dims): **Own Wide Bank-Shot Summary** (`H = 40t`, gate `dist < 4.0 * scale && bfs >= 0 && bfs <= 5`):
  - Left side `[176..180]`: scan `δ ∈ {-40, -50, -60, -70, -80, -90}`; select hit with `!self_hit` minimizing `score = abs(δ)/10 + first_opp_t` (break ties by smaller `abs(δ)`). Output `[1, sin(δ°), cos(δ°), min(1.0, score/50.0), min(bnc,3)/3.0]`, else `[0, 0, 0, 1.0, 0]`.
  - Right side `[181..185]`: scan `δ ∈ {+40, +50, +60, +70, +80, +90}`; identical selection & output.
  - Mirror: swap `[176..180]` ↔ `[181..185]`, with **`SIGN[177] = -1, SIGN[182] = -1`** (the `sin(δ°)` channels), all other 8 channels `+1`!
- `[186..193]` (8 dims): **Opp Wide Bank-Shot Threat Summary** (`H = 40t`, same gate `dist < 4.0 * scale && bfs >= 0 && bfs <= 5`):
  - Left side `[186..189]`: scan `δ ∈ {-40..-90}` from opp; select hit on `own` minimizing `score = abs(δ)/10 + first_own_t`. Output `[1, sin(δ°), cos(δ°), min(1.0, score/50.0)]`, else `[0, 0, 0, 1.0]`.
  - Right side `[190..193]`: scan `δ ∈ {+40..+90}` from opp; identical.
  - Mirror: swap `[186..189]` ↔ `[190..193]`, with **`SIGN[187] = -1, SIGN[191] = -1`** (`sin(δ°)`), all other 6 channels `+1`!

### Block 7: Escape, Arc-Dodge & Checkmate Probes `[194, 242)` (48 dims)
- `[194..202]` (9 dims): `dodge_9` (live bullets, `18t`, using `V4Ballistics` unified trajectory — NO duplicate bullet flight!). Mirror: `PERM_MOV9`, `SIGN = +1`.
- `[203..210]` (8 dims): **`dodge_arc_8`** (live bullets, `30t`, unified trajectory):
  - `0`: Fwd (`action_bits(encode_action(+1, 0, 0))`) for 30t
  - `1`: Back (`encode_action(-1, 0, 0)`) for 30t
  - `2`: Left+Fwd for 4t, then Fwd for 26t
  - `3`: Right+Fwd for 4t, then Fwd for 26t
  - `4`: Left+Fwd for 9t, then Fwd for 21t
  - `5`: Right+Fwd for 9t, then Fwd for 21t
  - `6`: Left+Back for 4t, then Back for 26t
  - `7`: Right+Back for 4t, then Back for 26t
  - Value = `survived / 30.0f` (`1.0f` if `bullet_count == 0 || !own.alive`). Bounding-circle reject `dx*dx + dy*dy > (0.35 * scale)^2` before `in_shape`!
  - Mirror: `[203, 204, 206, 205, 208, 207, 210, 209]`, `SIGN = +1`.
- `[211..219]` (9 dims): `threat_dodge_9` (opp 7 shots `{-30..+30}`, `18t`, gate `dist < 4.0 * scale`, `opp.alive && opp.bullets_fired < 5`). Mirror: `PERM_MOV9`, `SIGN = +1`.
- `[220..228]` (9 dims): `fire_self_trap_9` (live bullets + own `0°` shot if `can_fire`, `24t`, gate `dist < 4.0 * scale`). Mirror: `PERM_MOV9`, `SIGN = +1`.
- `[229..237]` (9 dims): `opp_dodge_9` (opp's 9 moves vs live bullets, `18t` — reuse seat `1-seat`'s `dodge_9` directly in dual-seat mode!). Mirror: `PERM_MOV9`, `SIGN = +1`.
- `[238..241]` (4 dims): `opp_checkmate_if_fire_4` (if `dist < 4.0 * scale && own.alive && opp.alive && can_fire`, probe opp's 9 moves for `18t` vs live bullets + own `0°` fresh shot `[unbounced or bounced harms opp!]`):
  - `238`: `killed_moves / 9.0` (`0.0` if gate false)
  - `239`: `max_m(surv_opp[m]) / 18.0` (`1.0` if gate false)
  - `240`: `max_m(fire_self_trap_9[m])` (`1.0` if gate false)
  - `241`: `count(opp_dodge_9[m] >= 1.0 - 1e-6) / 9.0`
  - Mirror: `PERM = id`, `SIGN = +1`.

### Block 8: Ammo Cadence `[242, 252)` (10 dims)
Own `[242..246]`, Opp `[247..251]`. All `PERM = id, SIGN = +1`:
- `+0`: `tanks[p].bullets_fired >= 5 ? min_life[p] / 250.0 : 0.0`
- `+1`: `count[p] > 0 ? min_life[p] / 250.0 : 0.0`
- `+2`: `bounced_cnt[p] / 5.0`
- `+3`: `min(frames_since_shot[p], 30) / 30.0`
- `+4`: `min(shots_last_30t[p], 5) / 5.0` *(popcount of 30-bit fire history mask in `G4SeatTracker`)*

### Block 9: Multi-Scale Public History & Jerk `[252, 272)` (20 dims)
- `[252..266]` (15 dims): For `k ∈ {3, 7, 15}` (offsets `252, 257, 262`):
  - `+0`: `valid` (+1)
  - `+1`: `clamp(opp_delta_ego.x / (k * v_f), -1.5, 1.5)` (+1)
  - `+2`: `clamp(opp_delta_ego.y / (k * v_f), -1.5, 1.5)` (**-1**)
  - `+3`: `clamp(norm(opp.rot - old_opp.rot) / (10.0 * k), -1.5, 1.5)` (**-1**)
  - `+4`: `clamp(own_delta_ego.x / (k * v_f), -1.5, 1.5)` (+1)
- `267`: `clamp(own_delta_7_ego.y / (7.0 * v_f), -1.5, 1.5)` (**-1**)
- `268`: `opp_accel_fwd`: if `ago(1)` & `ago(2)` valid: `clamp(dot((pos_opp(t)-pos_opp(t-1)) - (pos_opp(t-1)-pos_opp(t-2)), ego.fwd) / v_f, -2.0, 2.0)` (+1)
- `269`: `opp_rot_accel`: if `ago(1)` & `ago(2)` valid: `clamp((norm(r(t)-r(t-1)) - norm(r(t-1)-r(t-2))) / 20.0, -2.0, 2.0)` (**-1**)
- `270`: `own_dir_flips_8t / 8.0` (+1) *(public count over last 8 transitions of sign flips in tank's own forward-velocity projection or rotation delta)*
- `271`: `opp_dir_flips_8t / 8.0` (+1)

---

## 3. Exact Bullet Token Matrix (`bul_obs[10][28]`, `bul_mask[10]`)

`PERM_BUL = identity`; `SIGN_BUL` is `+1` EXCEPT indices **`{1, 3, 17, 19, 21, 23, 25}`** which are **`-1`**!
- `[0..19]`: Identical to V3 (`pos_ego(2)/(6s)`, `vel_ego(2)/v_b`, `is_own`, `has_bounced`, `harm_own`, `harm_opp`, `life/250`, `own_cpa(t/60, d/s_or_-1, hit)`, `opp_cpa(t/60, d/s_or_-1, hit)`, `bounces_before_hit/3`, `clamp(own_cpa_pos_ego/s, -3, 3)(2)`, `own_cpa_vel_ego/v_b(2)`).
- `[20..21]`: `ego.project(b_pos - there) / (6 * scale)` (`[21]` sign `-1`).
- `[22..23]`: if `co.distance_sq < NO_WALL`: `clamp(ego.project(co.position - there) / scale, -3, 3)`, else `0, 0` (`[23]` sign `-1`).
- `[24..25]`: if `co.distance_sq < NO_WALL`: `ego.project(co.velocity) / bullet_speed`, else `0, 0` (`[25]` sign `-1`).
- `[26]`: `time_to_next_bounce / 30.0` (first tick `t ∈ [1..30]` during the unified 60t flight where `events.size > 0`; `1.0f` if no bounce within 30t).
- `[27]`: `closing_speed_own` = `d = hypot(b - here); d > 1e-6 ? clamp(-dot(b - here, b_vel) / (d * bullet_speed), -1.0, 1.0) : 0.0`.

---

## 4. Exact `V4-Hydra-SimBa` (`V4NET004`) Forward Math & Binary Format

### 4.1 Exact Math
- `obs_norm`: `s[i] = (self_obs[i] - obs_mean[i]) * obs_inv_std[i]`.
- `act(z)`:
  - `act_kind == 0` (`SCReLU`): `c = clamp(z, 0.0f, 1.0f); return c * c;`
  - `act_kind == 1` (`ClippedSiLU`): `clamp(z / (1.0f + exp(-z)), -0.28f, 4.0f)`.
- `hnorm(x)` (`x ∈ R^H`): `inv_rms = 1.0f / sqrt(mean(x^2) + 1e-6f); return x * inv_rms;`
- **Bullet Attention Sink (FP32)**:
  - For active `k` (`mask[k] > 0.5f`): `h_b[k] = act(bul_fc2(act(bul_fc1(bul_obs[k])))) ∈ R^96`.
  - `q = bul_q(s) ∈ R^96`, `K_k = bul_k(h_b[k]) ∈ R^96`, `V_k = bul_v(h_b[k]) ∈ R^96`, `sink_k ∈ R^96` (4 heads × 24 dims, scale `inv_sqrt24 = 0.20412414523f`).
  - Per head `h ∈ {0..3}`: softmax over `{s_sink, s_{active k}}`; `z_attn_h = sum_{active k} alpha_{h,k} * V_{k,h}` (`0` when 0 active bullets).
  - `z_max[c] = max_{active k} h_b[k][c]` (`0` when 0 active bullets).
  - `joined = [s[272], z_attn[96], z_max[96]] ∈ R^464`.
- **Input Projection (FP32 / FP16-F16C)**: `x = hnorm(in_scale * in_fc(joined)) ∈ R^H`.
- **SimBa Residual Block**:
  - `a = act(s1 * fc1(x))`
  - `u = hnorm(fc2(a))`
  - `alpha_c = clamp(alpha, 0.01f, 0.99f)`
  - `x_next = hnorm(x + alpha_c * (u - x))`
- **Towers & Heads (FP32)**:
  - `h_stem = stem_blocks(x)` (`stem_blocks` blocks)
  - `h_pol = policy_blocks(h_stem)` (`policy_blocks` blocks; identity if 0)
  - `h_val = value_blocks(h_stem)` (`value_blocks` blocks; identity if 0)
  - `logits = pol(h_pol) [18]`, `wdl = val_wdl(h_val) [3]`, `legacy = val_legacy(h_val) [1]`.

### 4.2 Exact Bit-Matching W8A8 Quantization Formula (AVX-VNNI & PyTorch QAT STE)
Applies ONLY to `fc1` and `fc2` inside every `SimBaBlock`. Boundary layers (`bul_*`, `in_fc`, `pol`, `val_wdl`, `val_legacy`) remain FP32!
1. Fold `s1` into `fc1`: `W_eff[r, :] = s1[r] * fc1.w[r, :]`, `b_eff[r] = s1[r] * fc1.b[r]`.
2. **Per-row symmetric INT8 weight quantization** (`W` shape `[H, H]`):
   - `w_scale[r] = max(max_c |W[r, c]|, 1e-8f) / 127.0f`
   - `W_q[r, c] = int8(clamp(round_nearest_even(W[r, c] / w_scale[r]), -127, 127))`
3. **`fc1` Activation Quantizer (Per-Group `G = 128` Asymmetric UINT8)**:
   - For each group `g ∈ {0 .. H/128 - 1}`:
     - `lo = min(x_g)`, `hi = max(x_g)`, `a_scale = max(hi - lo, 1e-6f) / 255.0f`
     - `x_q[c] = uint8(clamp(round_nearest_even((x[c] - lo) / a_scale), 0, 255))`
     - `y[r] = b_eff[r] + w_scale[r] * sum_g (a_scale[g] * dot_u8_i8(x_q_g, W_q_{r,g}) + lo[g] * sum_{c in g} W_q[r, c])`
4. **`fc2` Activation Quantizer**:
   - When `act_kind == 0` (`SCReLU`, `a ∈ [0, 1]`): **FIXED-RANGE UINT8**:
     - `a_q[c] = uint8(clamp(round_nearest_even(a[c] * 255.0f), 0, 255))`
     - `y[r] = fc2.b[r] + (w_scale[r] / 255.0f) * dot_u8_i8(a_q, W_q[r, :])`
   - When `act_kind == 1` (`ClippedSiLU`): reuse the same per-group `G = 128` asymmetric UINT8 quantizer!

### 4.3 `V4NET004` Binary File Layout (Little-Endian)
1. Magic: `8` bytes `"V4NET004"`
2. Header: `16 × int32_t` (`64` bytes):
   `[4, 272, 10, 28, 96, 4, 18, H, stem_blocks, policy_blocks, value_blocks, 3, act_kind, 128, flags, 0]`
3. FP32 tensor stream (row-major `[out, in]`):
   - `obs_mean[272]`, `obs_inv_std[272]`
   - `bul_fc1.w[96,28]`, `bul_fc1.b[96]`, `bul_fc2.w[96,96]`, `bul_fc2.b[96]`
   - `bul_q.w[96,272]`, `bul_q.b[96]`, `bul_k.w[96,96]`, `bul_k.b[96]`, `bul_v.w[96,96]`, `bul_v.b[96]`, `sink_k[96]`
   - `in_fc.w[H,464]`, `in_fc.b[H]`, `in_scale[H]`
   - Blocks in order `stem[0..S-1]`, `policy[0..P-1]`, `value[0..V-1]`:
     each: `fc1.w[H,H]`, `fc1.b[H]`, `s1[H]`, `fc2.w[H,H]`, `fc2.b[H]`, `alpha[H]`
   - `pol.w[18,H]`, `pol.b[18]`, `val_wdl.w[3,H]`, `val_wdl.b[3]`, `val_legacy.w[1,H]`, `val_legacy.b[1]`
- Exact FP32 param counts:
  - `V4-Hydra-SimBa (H=512, 2+2+2)`: **`3,465,462`** params (`13,861,920` bytes total incl. 72-byte header).
  - `V4-FastRoll (H=256, 3+0+0)`: **`578,806`** params (`2,315,296` bytes total incl. 72-byte header).

### 4.4 `V4QMAT02` Binary File Layout (Little-Endian)
Identical anti-symmetric low-rank bilinear Q-head operating on `(h_val_0, h_val_1)`:
- Magic `"V4QMAT02"` (`8` bytes) + `<4i` (`hidden_dim`, `num_actions=18`, `rank=16`, `flags=0`) + FP32 tensors `u_proj.{w,b}`, `v_proj.{w,b}`, `b_own.{w,b}`, `b_opp.{w,b}`.

---

## 5. Exact C ABI (`v4_c_api.hpp` → `tt_vec_env_v4.dll` / `libtt_vec_env_v4.so`)

```cpp
extern "C" {
void  v4_g4_get_constants(std::int32_t out[12]);
void* v4_g4_pool_create(std::int32_t num_envs, std::int32_t num_threads,
                        std::int32_t default_cap, std::uint64_t master_seed);
void  v4_g4_pool_destroy(void* handle);
void  v4_g4_pool_set_curriculum(void* handle, float snap_prob, float synth_prob,
                                float cap750_prob, float contempt_c);
// out_poses: [num_envs, 2, 4] float32 = {x/scale, y/scale, rot_deg, fired_this_tick} (optional, may be nullptr)
// out_v3_*:  optional exact Schema V3 observations for Kickstarting (all 3 non-null or all nullptr)
void  v4_g4_pool_reset_all(void* handle, std::uint64_t master_seed,
                           float* out_self, float* out_bul, float* out_mask,
                           std::uint8_t* out_natural, float* out_poses,
                           float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
// Async range step over [start_env, end_env): ALL worker threads execute this slice in parallel!
// Output buffers are indexed relative to slice start (0 .. end_env - start_env - 1) so Bank A / Bank B
// can pass independent contiguous buffers cleanly.
void  v4_g4_pool_step_range_async(void* handle, std::int32_t start_env, std::int32_t end_env,
                                  const std::int32_t* actions,
                                  float* out_self, float* out_bul, float* out_mask,
                                  float* out_rewards, std::uint8_t* out_dones,
                                  std::uint8_t* out_truncs, std::int32_t* out_winners,
                                  std::uint8_t* out_natural, std::uint8_t* out_died_mask,
                                  float* out_poses,
                                  float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
void  v4_g4_pool_wait(void* handle);
// Convenience synchronous full-pool step (calls step_range_async(0, N) + wait).
void  v4_g4_pool_step(void* handle, const std::int32_t* actions,
                      float* out_self, float* out_bul, float* out_mask,
                      float* out_rewards, std::uint8_t* out_dones,
                      std::uint8_t* out_truncs, std::int32_t* out_winners,
                      std::uint8_t* out_natural, std::uint8_t* out_died_mask,
                      float* out_poses,
                      float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
void  v4_g4_pool_scripted_actions_range(void* handle, std::int32_t seat, std::int32_t bot_kind,
                                        std::int32_t start_env, std::int32_t end_env,
                                        std::int32_t* out_actions);
// C++ V4NET004 runtime parity hooks (quant_mode: 0=fp32, 1=int8)
void* v4_g4_net_load(const char* path, std::int32_t quant_mode);
void  v4_g4_net_free(void* net);
void  v4_g4_net_forward_batch(void* net, std::int32_t batch,
                              const float* self, const float* bul, const float* mask,
                              float* out_logits, float* out_wdl, float* out_legacy,
                              float* out_emb_val); // out_emb_val may be nullptr
}
```


---

## 6. Phase 3 Collector Binary Shard Formats (`G4VCAL01` & `G4QDAT01`)

All fields are little-endian. Shards are written directly to `/dev/shm` during Phase 3 on the cloud VPS.

### 6.1 Value-Calibration Shard (`G4VCAL01`, written by `gen-g4-valcal-data`, read by `train_g4_valcal.py`)
- **Header (`24` bytes)**:
  - Magic `8` bytes: `"G4VCAL01"`
  - `int32_t self_dim` (`272`), `int32_t max_bullets` (`10`), `int32_t bul_dim` (`28`), `int32_t record_count` (`N`, or `0` while streaming — reader computes `N = (file_size - 24) / record_bytes` if `record_count == 0`).
- **Records (`N` consecutive fixed-size records, `2268` bytes each)**:
  - `float32 self_obs[272]` (`1088` bytes)
  - `float32 bul_obs[10 * 28]` (`1120` bytes)
  - `float32 bul_mask[10]` (`40` bytes)
  - `float32 wdl_target[3]` (`12` bytes: exact terminal outcome `{1,0,0}`, `{0,1,0}`, or `{0,0,1}`)
  - `float32 search_value` (`4` bytes: root `M2-H` QRE value in `[-1, +1]`, or `0.0f` if pure)
  - `uint8_t is_close` (`1` byte: `1` if `dist < 4.0*scale`), `uint8_t is_searched` (`1` byte), `uint16_t ply` (`2` bytes: active tick).
  - Total record bytes = `1088 + 1120 + 40 + 12 + 4 + 4 = 2268` bytes!

### 6.2 Joint Q-Head Shard (`G4QDAT01`, written by `gen-g4-qhead-data`, read by `train_g4_qhead.py`)
- **Header (`24` bytes)**:
  - Magic `8` bytes: `"G4QDAT01"`
  - `int32_t hidden_dim` (`512` or `256`), `int32_t k_actions` (`8`), `int32_t num_actions` (`18`), `int32_t record_count` (`N`, or `0` while streaming — reader computes `N = (file_size - 24) / record_bytes` if `record_count == 0`).
- **Records (`N` consecutive fixed-size records)**:
  - `float32 h_val_0[hidden_dim]` (seat-0 `V4-Hydra` post-Value-Tower embedding `h_val`!)
  - `float32 h_val_1[hidden_dim]` (seat-1 `V4-Hydra` post-Value-Tower embedding `h_val`!)
  - `int32_t row_actions[8]` (seat-0 candidate action IDs in `[0..17]`)
  - `int32_t col_actions[8]` (seat-1 candidate action IDs in `[0..17]`)
  - `float32 q_seat0[8 * 8]` (seat-0 zero-sum rollout payoff matrix in `[-1, +1]`, row-major `[r * 8 + c]`)
  - `float32 valid_mask[8 * 8]` (`1.0f` for valid evaluated cells, `0.0f` for padded/skipped cells)
  - Total record bytes for `H=512`: `2048 + 2048 + 32 + 32 + 256 + 256 = 4672` bytes!
