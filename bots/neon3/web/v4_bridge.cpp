// Native WebAssembly bridge for Neon 3 pure-network bots:
//   kind 0 = Neon 3            (g4_hydra_valcal.v4net4, Gen 4 512 pure net)
//   kind 1 = Neon 3 Aggressive (g4_expl_agg_bonus.v4net4, Gen 4 Aggressive 512)
//
// ZERO shadow simulator: every frame builds v4::PublicFrame directly from the
// authoritative kf_engine.wasm render buffer + schema-24 observation, so Neon 3
// can never desync from the live game (human play, continuous inputs, immediate
// fire, wheel instant-turn, Laika, Killfield, or long matches).
#include "v4/g4_features.hpp"
#include "v4/g4_schema.hpp"
#include "v4/nn_runtime.hpp"

#include <emscripten/emscripten.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

namespace {
inline float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x03ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            std::uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline bool read_fp16_floats(std::istream& file, float* dst, std::size_t count) {
    std::vector<std::uint16_t> buf(count);
    if (!file.read(reinterpret_cast<char*>(buf.data()), count * sizeof(std::uint16_t)) ||
        file.peek() != std::char_traits<char>::eof())
        return false;
    for (std::size_t i = 0; i < count; ++i) dst[i] = fp16_to_fp32(buf[i]);
    return true;
}

inline float simd_reduce(__m256 sum) {
    auto total = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    total = _mm_add_ps(total, _mm_movehl_ps(total, total));
    total = _mm_add_ss(total, _mm_shuffle_ps(total, total, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(total);
}

template<int Out, int In>
void simd_linear(const v4::Linear<Out, In>& params, const float* input, float* output) {
    for (int i = 0; i < Out; ++i) {
        const float* weight = params.weight.data() + i * In;
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        int j = 0;
        for (; j + 31 < In; j += 32) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(input + j), _mm256_loadu_ps(weight + j), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(input + j + 8), _mm256_loadu_ps(weight + j + 8), b);
            c = _mm256_fmadd_ps(_mm256_loadu_ps(input + j + 16), _mm256_loadu_ps(weight + j + 16), c);
            d = _mm256_fmadd_ps(_mm256_loadu_ps(input + j + 24), _mm256_loadu_ps(weight + j + 24), d);
        }
        for (; j + 15 < In; j += 16) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(input + j), _mm256_loadu_ps(weight + j), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(input + j + 8), _mm256_loadu_ps(weight + j + 8), b);
        }
        if (j + 7 < In) {
            c = _mm256_fmadd_ps(_mm256_loadu_ps(input + j), _mm256_loadu_ps(weight + j), c);
            j += 8;
        }
        float sum = simd_reduce(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
        for (; j < In; ++j) sum = std::fma(input[j], weight[j], sum);
        output[i] = sum + params.bias[i];
    }
}

struct G4Block512 {
    v4::Linear<512, 512> fc1;
    float s1[512];
    v4::Linear<512, 512> fc2;
    float alpha[512];
};

struct G4PolicyWeights512 {
    static constexpr int K = v4::G4_BULLET_HIDDEN;
    float mean[v4::G4_SELF_DIM], inv_std[v4::G4_SELF_DIM];
    v4::Linear<K, v4::G4_BULLET_DIM> bul_fc1;
    v4::Linear<K, K> bul_fc2;
    v4::Linear<K, v4::G4_SELF_DIM> bul_q;
    v4::Linear<K, K> bul_k, bul_v;
    float sink[K];
    v4::Linear<512, v4::G4_NET_INPUT> in_fc;
    float in_scale[512];
    G4Block512 blocks[4]; // 2 shared stem + 2 policy tower
    v4::Linear<v4::G4_NUM_ACTIONS, 512> pol;
};
static_assert(sizeof(G4PolicyWeights512) == 2410738 * sizeof(float));

template<int H>
inline void g4_hnorm(float (&x)[H]) {
    auto a = _mm256_setzero_ps(), b = a;
    for (int k = 0; k < H; k += 16) {
        const auto x0 = _mm256_loadu_ps(x + k), x1 = _mm256_loadu_ps(x + k + 8);
        a = _mm256_fmadd_ps(x0, x0, a);
        b = _mm256_fmadd_ps(x1, x1, b);
    }
    const float scale = 1.0f / std::sqrt(simd_reduce(_mm256_add_ps(a, b)) / H + 1e-6f);
    const auto inv = _mm256_set1_ps(scale);
    for (int k = 0; k < H; k += 8)
        _mm256_storeu_ps(x + k, _mm256_mul_ps(_mm256_loadu_ps(x + k), inv));
}

template<int N>
inline void g4_activate(float (&x)[N], bool screlu) {
    if (screlu) {
        for (float& v : x) {
            const float c = std::clamp(v, 0.0f, 1.0f);
            v = c * c;
        }
    } else {
        for (float& v : x) v = std::clamp(v / (1.0f + std::exp(-v)), -0.28f, 4.0f);
    }
}

inline float g4_attn_score(const float* q, const float* key) {
    auto sum = _mm256_mul_ps(_mm256_loadu_ps(q), _mm256_loadu_ps(key));
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(q + 8), _mm256_loadu_ps(key + 8), sum);
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(q + 16), _mm256_loadu_ps(key + 16), sum);
    return simd_reduce(sum) * 0.20412414523f;
}

struct G4Pure512 {
    G4PolicyWeights512 w;
    bool screlu = true;

    static std::unique_ptr<G4Pure512> load(const char* path) {
        if (!path) return {};
        std::ifstream file(path, std::ios::binary);
        char magic[8];
        auto header = v4::G4_NET_HEADER;
        if (!file.read(magic, sizeof(magic)) ||
            std::memcmp(magic, v4::G4_NET_MAGIC, 8) != 0 ||
            !file.read(reinterpret_cast<char*>(header.data()), sizeof(header)))
            return {};
        if (header[12] != 0 && header[12] != 1) return {};
        const bool pol_only = (header == v4::g4_net_header(512, 2, 2, 0, header[12], header[14]));
        const bool full_net = (header == v4::g4_net_header(512, 2, 2, 2, header[12], header[14]));
        if (!pol_only && !full_net) return {};
        auto net = std::make_unique<G4Pure512>();
        if (pol_only) {
            const std::size_t n_floats = sizeof(net->w) / sizeof(float);
            const auto pos = file.tellg();
            file.seekg(0, std::ios::end);
            const std::size_t rem = std::size_t(file.tellg() - pos);
            file.seekg(pos);
            if (rem == n_floats * sizeof(std::uint16_t)) {
                if (!read_fp16_floats(file, reinterpret_cast<float*>(&net->w), n_floats)) return {};
            } else {
                if (!file.read(reinterpret_cast<char*>(&net->w), sizeof(net->w)) ||
                    file.peek() != std::char_traits<char>::eof())
                    return {};
            }
        } else {
            const std::size_t prefix_bytes = offsetof(G4PolicyWeights512, pol);
            if (!file.read(reinterpret_cast<char*>(&net->w), prefix_bytes)) return {};
            file.seekg(2 * sizeof(G4Block512), std::ios::cur);
            if (!file.read(reinterpret_cast<char*>(&net->w.pol), sizeof(net->w.pol))) return {};
        }
        net->screlu = (header[12] == 0);
        return net;
    }

    void forward_policy(const float* self, const float* bullets, const float* mask, float* logits) const {
        constexpr int K = v4::G4_BULLET_HIDDEN;
        float joined[v4::G4_NET_INPUT]{};
        float normalized[v4::G4_SELF_DIM];
        for (int i = 0; i < v4::G4_SELF_DIM; ++i)
            joined[i] = normalized[i] = (self[i] - w.mean[i]) * w.inv_std[i];

        int active[v4::G4_MAX_BULLETS], count = 0;
        for (int k = 0; k < v4::G4_MAX_BULLETS; ++k)
            if (mask[k] > 0.5f) active[count++] = k;

        if (count > 0) {
            float query[K];
            simd_linear(w.bul_q, normalized, query);
            float value[v4::G4_MAX_BULLETS][K];
            float scores[v4::G4_ATTN_HEADS][v4::G4_MAX_BULLETS];
            auto* max_pool = joined + v4::G4_SELF_DIM + K;
            for (int k = 0; k < count; ++k) {
                float inner[K], encoded[K], key[K];
                simd_linear(w.bul_fc1, bullets + active[k] * v4::G4_BULLET_DIM, inner);
                g4_activate(inner, screlu);
                simd_linear(w.bul_fc2, inner, encoded);
                g4_activate(encoded, screlu);
                simd_linear(w.bul_k, encoded, key);
                simd_linear(w.bul_v, encoded, value[k]);
                for (int j = 0; j < K; ++j)
                    max_pool[j] = (k == 0) ? encoded[j] : std::max(max_pool[j], encoded[j]);
                for (int h = 0; h < v4::G4_ATTN_HEADS; ++h)
                    scores[h][k] = g4_attn_score(query + 24 * h, key + 24 * h);
            }
            for (int h = 0; h < v4::G4_ATTN_HEADS; ++h) {
                const int offset = 24 * h;
                const float sink = g4_attn_score(query + offset, w.sink + offset);
                const float* sc = scores[h];
                const float maximum = std::max(sink, *std::max_element(sc, sc + count));
                float total = std::exp(sink - maximum), mass[v4::G4_MAX_BULLETS];
                for (int k = 0; k < count; ++k) {
                    mass[k] = std::exp(sc[k] - maximum);
                    total += mass[k];
                }
                auto* dst = joined + v4::G4_SELF_DIM + offset;
                for (int k = 0; k < count; ++k) {
                    const float prob = mass[k] / total;
                    for (int j = 0; j < 24; ++j) dst[j] += prob * value[k][offset + j];
                }
            }
        }

        float x[512];
        simd_linear(w.in_fc, joined, x);
        for (int j = 0; j < 512; ++j) x[j] *= w.in_scale[j];
        g4_hnorm(x);
        for (int b = 0; b < 4; ++b) {
            const auto& blk = w.blocks[b];
            float inner[512], delta[512];
            simd_linear(blk.fc1, x, inner);
            for (int j = 0; j < 512; ++j) inner[j] *= blk.s1[j];
            g4_activate(inner, screlu);
            simd_linear(blk.fc2, inner, delta);
            g4_hnorm(delta);
            for (int j = 0; j < 512; ++j) {
                const float alpha = std::clamp(blk.alpha[j], 0.01f, 0.99f);
                x[j] += alpha * (delta[j] - x[j]);
            }
            g4_hnorm(x);
        }
        simd_linear(w.pol, x, logits);
    }
};

int count_reachable(int w, int h, const std::uint8_t* cells, int sx, int sy) {
    if (sx < 0 || sx >= w || sy < 0 || sy >= h) return w * h;
    bool vis[tt::Round::max_cells]{};
    int q[tt::Round::max_cells], head = 0, tail = 0;
    const int start = sx * h + sy;
    vis[start] = true;
    q[tail++] = start;
    while (head < tail) {
        const int u = q[head++];
        const int x = u / h, y = u % h;
        const auto push = [&](int nx, int ny) {
            const int v = nx * h + ny;
            if (!vis[v]) { vis[v] = true; q[tail++] = v; }
        };
        if (x > 0 && !(cells[x * h + y] & 2)) push(x - 1, y);
        if (x + 1 < w && !(cells[(x + 1) * h + y] & 2)) push(x + 1, y);
        if (y > 0 && !(cells[x * h + (y - 1)] & 1)) push(x, y - 1);
        if (y + 1 < h && !(cells[x * h + y] & 1)) push(x, y + 1);
    }
    return std::max(1, tail);
}

std::unique_ptr<G4Pure512> g_g4;
std::unique_ptr<G4Pure512> g_g4_agg;

struct Bot {
    int kind = 0; // 0 = Neon 3, 1 = Neon 3 Aggressive
    int max_frames = 750;
    int last_round = -1;
    std::uint64_t round_start_frame = 0;
    bool has_prev = false;
    v4::PublicFrame prev_frame{};
    v4::G4MazeExt maze;
    v4::G4SeatTracker tracker;
    int active_ticks = 0;
    int last_action = v4::IDLE_ACTION;
    std::uint32_t next_bullet_id = 0;
    double last_ms = 0.0;
};

struct BotSnapshot {
    int kind = 0;
    int max_frames = 750;
    int last_round = -1;
    std::uint64_t round_start_frame = 0;
    bool has_prev = false;
    v4::PublicFrame prev_frame{};
    v4::G4SeatTracker tracker;
    int active_ticks = 0;
    int last_action = v4::IDLE_ACTION;
    std::uint32_t next_bullet_id = 0;
};

std::vector<std::unique_ptr<Bot>> g_bots;
std::vector<std::unique_ptr<BotSnapshot>> g_snaps;

Bot* bot(int id) {
    return id >= 0 && id < int(g_bots.size()) ? g_bots[id].get() : nullptr;
}

BotSnapshot* snap_ptr(int sid) {
    return sid >= 1 && sid <= int(g_snaps.size()) ? g_snaps[sid - 1].get() : nullptr;
}
} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int v4_init() {
    if (g_g4 && g_g4_agg) return 1;
    g_g4 = G4Pure512::load("/w/g4_hydra_valcal.v4net4");
    g_g4_agg = G4Pure512::load("/w/g4_expl_agg_bonus.v4net4");
    if (!g_g4 || !g_g4_agg) return 0;
    v4::prewarm_footprints();
    return 1;
}

EMSCRIPTEN_KEEPALIVE int v4_new(int kind, int max_frames) {
    auto b = std::make_unique<Bot>();
    b->kind = kind;
    b->max_frames = max_frames > 0 ? max_frames : 750;
    for (int i = 0; i < int(g_bots.size()); ++i) {
        if (!g_bots[i]) {
            g_bots[i] = std::move(b);
            return i;
        }
    }
    g_bots.push_back(std::move(b));
    return int(g_bots.size()) - 1;
}

EMSCRIPTEN_KEEPALIVE void v4_free(int id) {
    if (bot(id)) g_bots[id].reset();
}

// Compute Discrete(18) action directly from kf_engine.wasm's live render buffer
// (HEADER=138 + walls*4 + tanks*6 + bullets*2) and schema-24 observation (1038 floats).
EMSCRIPTEN_KEEPALIVE int v4_act_live(int id, int seat, const float* render, const float* obs) {
    Bot* b = bot(id);
    if (!b || seat < 0 || seat > 1 || !render || !obs) return v4::IDLE_ACTION;
    const double t0 = emscripten_get_now();

    const int w = int(render[0]);
    const int h = int(render[1]);
    const double scale = std::min(400.0 / (h + 0.125), 692.0 / (w + 0.125));
    const double half = std::floor(scale / 16.0);
    const int n_walls = int(render[5]);
    const int n_tanks = int(render[6]);
    const int n_bullets_render = int(render[7]);
    const std::uint64_t frame_num = std::uint64_t(std::max(0.0f, render[8]));
    const int round_num = int(render[9]);
    const bool frozen = render[14] > 0.5f;

    if (w < 1 || w > 12 || h < 1 || h > 10 || n_tanks < 2 || scale <= 0.0) {
        b->last_ms = emscripten_get_now() - t0;
        return v4::IDLE_ACTION;
    }

    const int tank_base = 138 + n_walls * 4;
    const int bullet_base = tank_base + n_tanks * 6;
    const bool new_round = (!b->has_prev || round_num != b->last_round || frame_num < b->prev_frame.frame);

    v4::PublicFrame cur{};
    cur.w = w;
    cur.h = h;
    cur.scale = scale;
    cur.half = half;
    cur.display_scale = 0.0055 * scale;
    cur.frame = frame_num;
    cur.max_frames = b->max_frames;

    if (new_round) {
        b->round_start_frame = frame_num;
        b->next_bullet_id = 0;
        for (int x = 0; x < w; ++x) {
            for (int y = 0; y < h; ++y) {
                const int base = (x * 10 + y) * 7;
                std::uint8_t bits = 0;
                if (y + 1 < h && obs[base + 3] > 0.5f) bits |= 1;
                if (x > 0 && obs[base + 4] > 0.5f) bits |= 2;
                cur.cells[x * h + y] = bits;
            }
        }
        const int sx = std::clamp(int(std::floor(render[tank_base] / scale)), 0, w - 1);
        const int sy = std::clamp(int(std::floor(render[tank_base + 1] / scale)), 0, h - 1);
        cur.reachable_count = count_reachable(w, h, cur.cells, sx, sy);
    } else {
        std::copy_n(b->prev_frame.cells, w * h, cur.cells);
        cur.reachable_count = b->prev_frame.reachable_count;
    }
    cur.round_start_frame = b->round_start_frame;

    for (int p = 0; p < 2; ++p) {
        const float* tp = render + tank_base + p * 6;
        cur.tanks[p] = {double(tp[0]), double(tp[1]), double(tp[2]), tp[3] > 0.5f, 0};
    }

    const double facing = (cur.tanks[seat].rotation - 90.0) * tt::deg;
    const double cf = std::cos(facing), sf = std::sin(facing);
    const double speed_mag = (4.5 / 7.0) * (scale / 50.0);
    const double span = (w + h) * scale;
    bool prev_used[v4::MAX_BULLETS]{};

    int bc = 0;
    for (int k = 0; k < v4::MAX_BULLETS; ++k) {
        if (!(obs[1028 + k] > 0.5f)) continue;
        const float* bo = obs + 900 + k * 10;
        double bx, by;
        if (k < n_bullets_render) {
            bx = double(render[bullet_base + k * 2]);
            by = double(render[bullet_base + k * 2 + 1]);
        } else {
            const double ahead = double(bo[0]) * span;
            const double left = double(bo[1]) * span;
            bx = cur.tanks[seat].x + ahead * cf - left * sf;
            by = cur.tanks[seat].y + ahead * sf + left * cf;
        }
        const double vx_ego = double(bo[2]);
        const double vy_ego = double(bo[3]);
        double vx = vx_ego * cf - vy_ego * sf;
        double vy = vx_ego * sf + vy_ego * cf;
        const double norm = std::hypot(vx, vy);
        if (norm > 1e-6) {
            vx = vx / norm * speed_mag;
            vy = vy / norm * speed_mag;
        }
        const std::uint8_t owner = (bo[4] > 0.5f) ? std::uint8_t(seat) : std::uint8_t(1 - seat);
        const bool bounced = bo[5] > 0.5f;
        const std::int16_t life = std::int16_t(std::clamp(int(std::lround(double(bo[6]) * 250.0)), 1, 250));

        std::uint32_t bid = 0;
        if (!new_round && b->has_prev && frame_num == b->prev_frame.frame + 1) {
            double best_d2 = (scale * 0.45) * (scale * 0.45);
            int best_idx = -1;
            for (int j = 0; j < b->prev_frame.bullet_count; ++j) {
                if (prev_used[j]) continue;
                const auto& pb = b->prev_frame.bullets[j];
                if (pb.owner != owner || pb.lifetime - life < 0 || pb.lifetime - life > 2) continue;
                const double dx = bx - pb.x, dy = by - pb.y;
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_idx = j; }
            }
            if (best_idx >= 0) {
                prev_used[best_idx] = true;
                bid = b->prev_frame.bullets[best_idx].id;
            }
        }
        if (bid == 0) bid = ++b->next_bullet_id;

        cur.bullets[bc++] = {bx, by, vx, vy, bid, life, owner, bounced};
        if (owner < 2) ++cur.tanks[owner].bullets_fired;
    }
    cur.bullet_count = std::uint8_t(bc);

    if (new_round) {
        b->maze.rebuild(cur);
        b->tracker.reset(cur, 0.0f, true);
        b->active_ticks = 0;
        b->last_action = v4::IDLE_ACTION;
    } else if (frame_num > b->prev_frame.frame) {
        if (b->prev_frame.tanks[0].alive && b->prev_frame.tanks[1].alive) ++b->active_ticks;
        b->tracker.observe(b->prev_frame, cur, seat, b->last_action);
    }

    int chosen = v4::IDLE_ACTION;
    if (!frozen && cur.tanks[seat].alive) {
        const int ticks = std::min(b->active_ticks, b->max_frames - 150);
        float self[v4::G4_SELF_DIM], bullets[v4::G4_MAX_BULLETS * v4::G4_BULLET_DIM], valid[v4::G4_MAX_BULLETS];
        float logits[v4::G4_NUM_ACTIONS];
        v4::extract_g4_features(cur, b->maze, b->tracker, seat, ticks, self, bullets, valid);
        (b->kind == 1 ? g_g4_agg : g_g4)->forward_policy(self, bullets, valid, logits);
        chosen = int(std::max_element(logits, logits + v4::G4_NUM_ACTIONS) - logits);
    }

    b->prev_frame = cur;
    b->last_round = round_num;
    b->has_prev = true;
    b->last_action = chosen;
    b->last_ms = emscripten_get_now() - t0;
    return chosen;
}

EMSCRIPTEN_KEEPALIVE double v4_last_ms(int id) {
    Bot* b = bot(id);
    return b ? b->last_ms : 0.0;
}

EMSCRIPTEN_KEEPALIVE int v4_snapshot(int id) {
    Bot* b = bot(id);
    if (!b) return 0;
    auto s = std::make_unique<BotSnapshot>();
    s->kind = b->kind;
    s->max_frames = b->max_frames;
    s->last_round = b->last_round;
    s->round_start_frame = b->round_start_frame;
    s->has_prev = b->has_prev;
    s->prev_frame = b->prev_frame;
    s->tracker = b->tracker;
    s->active_ticks = b->active_ticks;
    s->last_action = b->last_action;
    s->next_bullet_id = b->next_bullet_id;
    for (int i = 0; i < int(g_snaps.size()); ++i) {
        if (!g_snaps[i]) {
            g_snaps[i] = std::move(s);
            return i + 1;
        }
    }
    g_snaps.push_back(std::move(s));
    return int(g_snaps.size());
}

EMSCRIPTEN_KEEPALIVE int v4_restore(int id, int sid) {
    Bot* b = bot(id);
    BotSnapshot* s = snap_ptr(sid);
    if (!b || !s) return 0;
    const bool same_maze = b->has_prev && s->has_prev &&
        b->prev_frame.w == s->prev_frame.w &&
        b->prev_frame.h == s->prev_frame.h &&
        std::memcmp(b->prev_frame.cells, s->prev_frame.cells,
                    std::size_t(s->prev_frame.w * s->prev_frame.h)) == 0;
    b->kind = s->kind;
    b->max_frames = s->max_frames;
    b->last_round = s->last_round;
    b->round_start_frame = s->round_start_frame;
    b->has_prev = s->has_prev;
    b->prev_frame = s->prev_frame;
    b->tracker = s->tracker;
    b->active_ticks = s->active_ticks;
    b->last_action = s->last_action;
    b->next_bullet_id = s->next_bullet_id;
    if (b->has_prev && !same_maze) b->maze.rebuild(b->prev_frame);
    return 1;
}

EMSCRIPTEN_KEEPALIVE void v4_snapshot_free(int sid) {
    if (sid >= 1 && sid <= int(g_snaps.size())) g_snaps[sid - 1].reset();
}

} // extern "C"
