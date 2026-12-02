#include "v4/g4_nn_runtime.hpp"
#include "v4/nn_runtime.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <random>

namespace v4 {
namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr int K = G4_BULLET_HIDDEN, A = G4_NUM_ACTIONS, D = G4_WDL_DIM, G = G4_QUANT_GROUP;

template<std::size_t N>
bool read_header(std::istream& file, const char* magic, std::array<std::int32_t, N>& header) {
    char actual[8];
    return file.read(actual, sizeof(actual)) && std::memcmp(actual, magic, 8) == 0 &&
           file.read(reinterpret_cast<char*>(header.data()), N*sizeof(std::int32_t));
}

template<class Weights>
bool read_weights(std::istream& file, Weights& weights) {
    static_assert(std::is_trivially_copyable_v<Weights> && std::is_standard_layout_v<Weights>);
    if (!file.read(reinterpret_cast<char*>(&weights), sizeof(weights)) ||
        file.peek() != std::char_traits<char>::eof() || file.bad()) return false;
    const auto* bytes = reinterpret_cast<const char*>(&weights);
    for (std::size_t i = 0; i < sizeof(weights); i += sizeof(float)) {
        float value;
        std::memcpy(&value, bytes+i, sizeof(value));
        if (!std::isfinite(value)) return false;
    }
    return true;
}

float reduce(__m256 sum) {
    auto total = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    total = _mm_add_ps(total, _mm_movehl_ps(total, total));
    total = _mm_add_ss(total, _mm_shuffle_ps(total, total, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(total);
}

template<int B, int Out, int In>
void linear(const Linear<Out, In>& params, const float (&input)[B][In], float (&output)[B][Out]) {
    constexpr int block_end = In / 32 * 32;
    constexpr int vector_end = In / 8 * 8;
    for (int row = 0; row < Out; ++row) {
        const float* weights = params.weight.data() + row * In;
        __m256 accum[B][4];
        for (auto& seat : accum)
            for (auto& lane : seat) lane = _mm256_setzero_ps();
        for (int j = 0; j < block_end; j += 32) {
            for (int i = 0; i < 4; ++i) {
                const auto w = _mm256_loadu_ps(weights + j + 8 * i);
                for (int p = 0; p < B; ++p)
                    accum[p][i] = _mm256_fmadd_ps(_mm256_loadu_ps(input[p] + j + 8 * i), w, accum[p][i]);
            }
        }
        for (int i = 0, j = block_end; j < vector_end; ++i, j += 8) {
            const auto w = _mm256_loadu_ps(weights + j);
            for (int p = 0; p < B; ++p)
                accum[p][i] = _mm256_fmadd_ps(_mm256_loadu_ps(input[p] + j), w, accum[p][i]);
        }
        for (int p = 0; p < B; ++p) {
            const auto& a = accum[p];
            float sum = reduce(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
            for (int k = vector_end; k < In; ++k) sum = std::fma(input[p][k], weights[k], sum);
            output[p][row] = sum + params.bias[row];
        }
    }
}


template<int H> struct Block {
    Linear<H, H> fc1;
    float s1[H];
    Linear<H, H> fc2;
    float alpha[H];
};

template<int H, int S, int P, int V> struct Weights {
    float mean[G4_SELF_DIM], inv_std[G4_SELF_DIM];
    Linear<K, G4_BULLET_DIM> bul_fc1;
    Linear<K, K> bul_fc2;
    Linear<K, G4_SELF_DIM> bul_q;
    Linear<K, K> bul_k, bul_v;
    float sink[K];
    Linear<H, G4_NET_INPUT> in_fc;
    float in_scale[H];
    Block<H> blocks[S+P+V];
    Linear<A, H> pol;
    Linear<D, H> val_wdl;
    Linear<1, H> val_legacy;
};
static_assert(sizeof(Weights<512,2,2,2>) == 3465462*sizeof(float));
static_assert(sizeof(Weights<256,3,0,0>) == 578806*sizeof(float));

template<int H>
void hnorm(float (&x)[H]) {
    auto a = _mm256_setzero_ps(), b = a;
    for (int k = 0; k < H; k += 16) {
        const auto x0 = _mm256_loadu_ps(x+k), x1 = _mm256_loadu_ps(x+k+8);
        a = _mm256_fmadd_ps(x0, x0, a);
        b = _mm256_fmadd_ps(x1, x1, b);
    }
    const float scale = 1.0f / std::sqrt(reduce(_mm256_add_ps(a, b))/H + 1e-6f);
    const auto inv = _mm256_set1_ps(scale);
    for (int k = 0; k < H; k += 8)
        _mm256_storeu_ps(x+k, _mm256_mul_ps(_mm256_loadu_ps(x+k), inv));
}

template<int N>
void activate(float (&x)[N], bool screlu) {
    if (screlu) {
        for (auto& v : x) {
            const float c = std::clamp(v, 0.0f, 1.0f);
            v = c*c;
        }
    } else {
        for (auto& v : x) v = std::clamp(v/(1.0f+std::exp(-v)), -0.28f, 4.0f);
    }
}

float attention_score(const float* q, const float* key) {
    auto sum = _mm256_mul_ps(_mm256_loadu_ps(q), _mm256_loadu_ps(key));
    for (int i : {8, 16}) sum = _mm256_fmadd_ps(_mm256_loadu_ps(q+i), _mm256_loadu_ps(key+i), sum);
    return reduce(sum)*0.20412414523f;
}

template<int B, int H, int S, int P, int V>
void encode(const Weights<H,S,P,V>& w, bool screlu, const G4Input* in, float (&joined)[B][G4_NET_INPUT]) {
    float normalized[B][G4_SELF_DIM];
    for (int p = 0; p < B; ++p)
        for (int i = 0; i < G4_SELF_DIM; ++i)
            joined[p][i] = normalized[p][i] = (in[p].self[i] - w.mean[i])*w.inv_std[i];

    int active[B][G4_MAX_BULLETS], count[B]{}, max_count = 0;
    for (int p = 0; p < B; ++p) {
        for (int k = 0; k < G4_MAX_BULLETS; ++k)
            if (in[p].mask[k] > 0.5f) active[p][count[p]++] = k;
        max_count = std::max(max_count, count[p]);
    }
    if (!max_count) return;
    float query[B][K];
    linear(w.bul_q, normalized, query);
    float value[B][G4_MAX_BULLETS][K];
    float scores[B][G4_ATTN_HEADS][G4_MAX_BULLETS];
    for (int k = 0; k < max_count; ++k) {
        float token[B][G4_BULLET_DIM]{}, inner[B][K], encoded[B][K], key[B][K], val[B][K];
        for (int p = 0; p < B; ++p)
            if (k < count[p]) std::copy_n(in[p].bullets + active[p][k]*G4_BULLET_DIM, G4_BULLET_DIM, token[p]);
        linear(w.bul_fc1, token, inner);
        for (auto& x : inner) activate(x, screlu);
        linear(w.bul_fc2, inner, encoded);
        for (auto& x : encoded) activate(x, screlu);
        linear(w.bul_k, encoded, key);
        linear(w.bul_v, encoded, val);
        for (int p = 0; p < B; ++p) {
            if (k >= count[p]) continue;
            auto* max_pool = joined[p] + G4_SELF_DIM+K;
            for (int j = 0; j < K; ++j)
                max_pool[j] = k == 0 ? encoded[p][j] : std::max(max_pool[j], encoded[p][j]);
            std::copy_n(val[p], K, value[p][k]);
            for (int h = 0; h < G4_ATTN_HEADS; ++h)
                scores[p][h][k] = attention_score(query[p]+24*h, key[p]+24*h);
        }
    }
    for (int p = 0; p < B; ++p) {
        if (!count[p]) continue;
        for (int h = 0; h < G4_ATTN_HEADS; ++h) {
            const int offset = 24*h;
            const float sink = attention_score(query[p]+offset, w.sink+offset);
            const auto* score = scores[p][h];
            const float maximum = std::max(sink, *std::max_element(score, score+count[p]));
            float total = std::exp(sink - maximum), mass[G4_MAX_BULLETS];
            for (int k = 0; k < count[p]; ++k) {
                mass[k] = std::exp(score[k] - maximum);
                total += mass[k];
            }
            auto* dst = joined[p] + G4_SELF_DIM + offset;
            for (int k = 0; k < count[p]; ++k) {
                const float prob = mass[k]/total;
                for (int j = 0; j < 24; ++j) dst[j] += prob*value[p][k][offset+j];
            }
        }
    }
}

// Four input bytes by eight output rows is one VNNI register. A block of
// 32 rows lets four independent accumulators share each activation broadcast.
template<int H>
struct Packed {
    static constexpr int rows = 32;
    alignas(32) std::int8_t w[H/rows][H/4][rows/8][32];
    alignas(32) int row_sum[H/G][H]{};
    float scale[H], fixed_scale[H], bias[H];

    void init(const Linear<H,H>& raw, const float* s1 = nullptr) {
        for (int r = 0; r < H; ++r) {
            const float fold = s1 ? s1[r] : 1.0f;
            float effective[H], peak = 1e-8f;
            for (int c = 0; c < H; ++c) {
                effective[c] = fold*raw.weight[r*H+c];
                peak = std::max(peak, std::abs(effective[c]));
            }
            bias[r] = fold*raw.bias[r];
            scale[r] = peak/127.0f;
            fixed_scale[r] = scale[r]/255.0f;
            for (int c = 0; c < H; ++c) {
                const float ratio = effective[c]/scale[r];
                const int q = std::clamp(_mm_cvttss_si32(_mm_round_ss(
                    _mm_setzero_ps(), _mm_set_ss(ratio), _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC)), -127, 127);
                set(r, c, q);
            }
        }
    }

    void set(int row, int col, int q) {
        w[row/rows][col/4][row/8%4][4*(row%8)+col%4] = std::int8_t(q);
        row_sum[col/G][row] += q;
    }
};

template<int H>
struct QuantBlock {
    Packed<H> fc1, fc2;
    explicit QuantBlock(const Block<H>& w) {
        fc1.init(w.fc1, w.s1);
        fc2.init(w.fc2);
    }
};

template<int B, int H>
struct QuantInput {
    std::uint8_t bytes[B][H];
    float scale[B][H/G], lo[B][H/G];
};

template<bool Fixed, int B, int H>
QuantInput<B,H> quantize(const float (&input)[B][H]) {
    QuantInput<B,H> q{};
    for (int p = 0; p < B; ++p)
        for (int g = 0; g < H/G; ++g) {
            const int start = g*G;
            if constexpr (!Fixed) {
                auto low = _mm256_loadu_ps(input[p]+start), high = low;
                for (int c = start+8; c < start+G; c += 8) {
                    const auto x = _mm256_loadu_ps(input[p]+c);
                    low = _mm256_min_ps(low, x);
                    high = _mm256_max_ps(high, x);
                }
                float lows[8], highs[8];
                _mm256_storeu_ps(lows, low);
                _mm256_storeu_ps(highs, high);
                const float lo = *std::min_element(lows, lows+8), hi = *std::max_element(highs, highs+8);
                q.lo[p][g] = lo;
                q.scale[p][g] = std::max(hi-lo, 1e-6f)/255.0f;
            }
            const auto lo = _mm256_set1_ps(q.lo[p][g]);
            const auto scale = _mm256_set1_ps(Fixed ? 255.0f : q.scale[p][g]);
            for (int c = start; c < start+G; c += 8) {
                const auto x = _mm256_loadu_ps(input[p]+c);
                const auto scaled = Fixed ? _mm256_mul_ps(x, scale) : _mm256_div_ps(_mm256_sub_ps(x, lo), scale);
                const auto rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
                const auto ints = _mm256_cvttps_epi32(rounded);
                const auto words = _mm_packs_epi32(_mm256_castsi256_si128(ints), _mm256_extracti128_si256(ints, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(q.bytes[p]+c), _mm_packus_epi16(words, words));
            }
        }
    return q;
}

inline __m256i broadcast_four(const std::uint8_t* bytes) {
    std::int32_t word;
    std::memcpy(&word, bytes, sizeof(word));
    return _mm256_set1_epi32(word);
}

// Compute G-column dots and collapse them in increasing group order. The
// fixed-range case can sum all groups as integers before one dequantization.
template<bool Fixed, bool Centered, int B, int H>
inline void accumulate(const Packed<H>& w, const QuantInput<B,H>& q, int first, int group,
                       const __m256i (&dots)[B][4], __m256 (&sum)[B][4]) {
    for (int p = 0; p < B; ++p) {
        for (int v = 0; v < 4; ++v) {
            const int row = first + v*8;
            auto d = dots[p][v];
            if constexpr (Centered) {
                const auto ws = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.row_sum[group]+row));
                d = _mm256_add_epi32(d, _mm256_slli_epi32(ws, 7));
            }
            if constexpr (Fixed) {
                const auto previous = _mm256_castps_si256(sum[p][v]);
                sum[p][v] = _mm256_castsi256_ps(_mm256_add_epi32(previous, d));
            } else {
                const auto ws = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.row_sum[group]+row));
                const auto lo = _mm256_mul_ps(_mm256_set1_ps(q.lo[p][group]), _mm256_cvtepi32_ps(ws));
                const auto scaled = _mm256_mul_ps(_mm256_set1_ps(q.scale[p][group]), _mm256_cvtepi32_ps(d));
                sum[p][v] = _mm256_add_ps(sum[p][v], _mm256_add_ps(scaled, lo));
            }
        }
    }
}

template<bool Fixed, int B, int H>
inline void finish(const Packed<H>& w, int first, const __m256 (&sum)[B][4], float (&out)[B][H]) {
    for (int p = 0; p < B; ++p)
        for (int v = 0; v < 4; ++v) {
            const int row = first + 8*v;
            const auto scale = _mm256_loadu_ps((Fixed ? w.fixed_scale : w.scale)+row);
            const auto bias = _mm256_loadu_ps(w.bias+row);
            const auto total = Fixed ? _mm256_cvtepi32_ps(_mm256_castps_si256(sum[p][v])) : sum[p][v];
            _mm256_storeu_ps(out[p]+row, _mm256_add_ps(bias, _mm256_mul_ps(scale, total)));
        }
}

template<bool Fixed, int B, int H>
void linear_avx2(const Packed<H>& w, const QuantInput<B,H>& q, float (&out)[B][H]) {
    const auto center = _mm256_set1_epi8(-128);
    const auto ones = _mm256_set1_epi16(1);
    for (int row = 0; row < H; row += Packed<H>::rows) {
        __m256 sum[B][4]{};
        const auto& weight = w.w[row/Packed<H>::rows];
        for (int g = 0; g < H/G; ++g) {
            __m256i dots[B][4]{};
            for (int c = g*G; c < (g+1)*G; c += 4) {
                __m256i signed_x[B], magnitude[B];
                for (int p = 0; p < B; ++p) {
                    signed_x[p] = _mm256_xor_si256(broadcast_four(q.bytes[p]+c), center);
                    magnitude[p] = _mm256_abs_epi8(signed_x[p]);
                }
                for (int v = 0; v < 4; ++v) {
                    const auto ws = _mm256_load_si256(reinterpret_cast<const __m256i*>(weight[c/4][v]));
                    for (int p = 0; p < B; ++p) {
                        // Centering bounds each adjacent pair by 2*128*127, so
                        // the signed 16-bit saturating instruction stays exact.
                        const auto pairs = _mm256_maddubs_epi16(magnitude[p], _mm256_sign_epi8(ws, signed_x[p]));
                        dots[p][v] = _mm256_add_epi32(dots[p][v], _mm256_madd_epi16(pairs, ones));
                    }
                }
            }
            accumulate<Fixed,true>(w, q, row, g, dots, sum);
        }
        finish<Fixed>(w, row, sum, out);
    }
}

template<bool Fixed, int B, int H>
__attribute__((target("avx2,fma,avxvnni")))
void linear_vnni(const Packed<H>& w, const QuantInput<B,H>& q, float (&out)[B][H]) {
    constexpr int width = Fixed ? H : G;
    for (int row = 0; row < H; row += Packed<H>::rows) {
        __m256 sum[B][4]{};
        const auto& weight = w.w[row/Packed<H>::rows];
        for (int g = 0; g < H/width; ++g) {
            __m256i dots[B][4]{};
            for (int c = g*width; c < (g+1)*width; c += 4) {
                __m256i x[B];
                for (int p = 0; p < B; ++p) x[p] = broadcast_four(q.bytes[p]+c);
                for (int v = 0; v < 4; ++v) {
                    const auto ws = _mm256_load_si256(reinterpret_cast<const __m256i*>(weight[c/4][v]));
                    for (int p = 0; p < B; ++p) dots[p][v] = _mm256_dpbusd_avx_epi32(dots[p][v], x[p], ws);
                }
            }
            accumulate<Fixed,false>(w, q, row, g, dots, sum);
        }
        finish<Fixed>(w, row, sum, out);
    }
}

template<bool Fixed, int B, int H>
void quant_linear(const Packed<H>& w, const float (&x)[B][H], float (&out)[B][H], bool vnni) {
    const auto q = quantize<Fixed>(x);
    if (vnni) linear_vnni<Fixed>(w, q, out);
    else linear_avx2<Fixed>(w, q, out);
}

template<int B, int H>
void residual(const Block<H>& block, const QuantBlock<H>* quant, bool vnni, bool screlu, float (&x)[B][H]) {
    float inner[B][H], delta[B][H];
    if (quant) {
        quant_linear<false>(quant->fc1, x, inner, vnni);
    } else {
        linear(block.fc1, x, inner);
        for (auto& seat : inner)
            for (int j = 0; j < H; ++j) seat[j] *= block.s1[j];
    }
    for (auto& seat : inner) activate(seat, screlu);
    if (!quant) linear(block.fc2, inner, delta);
    else if (screlu) quant_linear<true>(quant->fc2, inner, delta, vnni);
    else quant_linear<false>(quant->fc2, inner, delta, vnni);

    for (int p = 0; p < B; ++p) {
        hnorm(delta[p]);
        for (int j = 0; j < H; ++j) {
            const float alpha = std::clamp(block.alpha[j], 0.01f, 0.99f);
            x[p][j] += alpha*(delta[p][j] - x[p][j]);
        }
        hnorm(x[p]);
    }
}

enum Head : unsigned { policy = 1, value = 2, full = policy|value };

template<int B, int H, int S, int P, int V>
void forward(const Weights<H,S,P,V>& w, const std::array<std::unique_ptr<QuantBlock<H>>, S+P+V>& q,
             bool vnni, bool screlu, unsigned heads, const G4Input* in, G4Output* out, float* const* embeddings) {
    float joined[B][G4_NET_INPUT]{}, stem[B][H];
    encode(w, screlu, in, joined);
    linear(w.in_fc, joined, stem);
    for (auto& seat : stem) {
        for (int j = 0; j < H; ++j) seat[j] *= w.in_scale[j];
        hnorm(seat);
    }
    const auto tower = [&](int first, int end, float (&x)[B][H]) {
        for (int i = first; i < end; ++i)
            residual(w.blocks[i], q[i].get(), vnni, screlu, x);
    };
    tower(0, S, stem);
    if (heads & policy) {
        float pol[B][H], logits[B][A];
        std::memcpy(pol, stem, sizeof(pol));
        tower(S, S+P, pol);
        linear(w.pol, pol, logits);
        for (int p = 0; p < B; ++p) std::copy_n(logits[p], A, out[p].logits);
    }
    if (heads & value) {
        float wdl[B][D], legacy[B][1];
        tower(S+P, S+P+V, stem);
        linear(w.val_wdl, stem, wdl);
        linear(w.val_legacy, stem, legacy);
        for (int p = 0; p < B; ++p) {
            std::copy_n(wdl[p], D, out[p].wdl);
            out[p].legacy = legacy[p][0];
            if (embeddings[p]) std::copy_n(stem[p], H, embeddings[p]);
        }
    }
}

template<int H> struct QWeights {
    Linear<G4_NUM_ACTIONS * G4QHead::rank, H> u, v;
    Linear<G4_NUM_ACTIONS, H> own, opp;
};

template<int H> struct QProjection {
    static constexpr int low_rank_rows = G4_NUM_ACTIONS * G4QHead::rank;
    static constexpr int groups = 4, block_rows = groups * 8;
    static constexpr int blocks = (2 * (low_rank_rows + G4_NUM_ACTIONS) + block_rows - 1) / block_rows;
    static constexpr int rows = blocks * block_rows;
    alignas(32) float weights[blocks][H][groups][8]{};
    alignas(32) float bias[rows]{};

    void pack(const QWeights<H>& raw) {
        int row = 0;
        const auto append = [&](const auto& layer) {
            for (int i = 0; i < int(layer.bias.size()); ++i, ++row) {
                bias[row] = layer.bias[i];
                for (int j = 0; j < H; ++j)
                    weights[row / block_rows][j][row / 8 % groups][row % 8] = layer.weight[i * H + j];
            }
        };
        append(raw.u);
        append(raw.v);
        append(raw.own);
        append(raw.opp);
    }

    void evaluate(const float* h0, const float* h1, float (&output)[2][rows]) const {
        for (int b = 0; b < blocks; ++b) {
            __m256 accum[2][groups]{};
            for (int j = 0; j < H; ++j) {
                const auto x0 = _mm256_set1_ps(h0[j]), x1 = _mm256_set1_ps(h1[j]);
                for (int g = 0; g < groups; ++g) {
                    const auto w = _mm256_load_ps(weights[b][j][g]);
                    accum[0][g] = _mm256_fmadd_ps(x0, w, accum[0][g]);
                    accum[1][g] = _mm256_fmadd_ps(x1, w, accum[1][g]);
                }
            }
            for (int g = 0; g < groups; ++g) {
                const int r = b * block_rows + 8 * g;
                const auto offsets = _mm256_load_ps(bias + r);
                for (int p = 0; p < 2; ++p)
                    _mm256_storeu_ps(output[p] + r, _mm256_add_ps(accum[p][g], offsets));
            }
        }
    }
};



template<bool Fixed, int B, int H>
bool verify_dots() {
    auto matrix = std::make_unique<Packed<H>>();
    std::int8_t weights[H][H];
    QuantInput<B,H> q{};
    std::mt19937 rng(4211);
    for (int r = 0; r < H; ++r) {
        matrix->scale[r] = matrix->fixed_scale[r] = 1.0f;
        matrix->bias[r] = 0.0f;
        for (int j = 0; j < H; ++j) {
            const auto byte = std::int8_t(r == 0 ? 127 : r == 1 ? -127 : int(rng()%255)-127);
            weights[r][j] = byte;
            matrix->set(r, j, byte);
        }
    }
    for (int p = 0; p < B; ++p) {
        for (int j = 0; j < H; ++j)
            q.bytes[p][j] = std::uint8_t(j < H/2 ? (p == 0 ? 255 : 0) : rng()%256);
        for (int g = 0; g < H/G; ++g) {
            q.scale[p][g] = g+1.0f;
            q.lo[p][g] = float(3-g);
        }
    }
    const bool vnni = G4Net::has_avxvnni();
    float out2[B][H], outv[B][H];
    linear_avx2<Fixed>(*matrix, q, out2);
    if (vnni) linear_vnni<Fixed>(*matrix, q, outv);
    for (int p = 0; p < B; ++p)
        for (int r = 0; r < H; ++r) {
            int expected = 0;
            for (int g = 0; g < H/G; ++g) {
                int dot = 0, sum = 0;
                for (int c = g*G; c < (g+1)*G; ++c) {
                    dot += int(weights[r][c])*int(q.bytes[p][c]);
                    sum += weights[r][c];
                }
                expected += Fixed ? dot : (g+1)*dot + (3-g)*sum;
            }
            if (out2[p][r] != expected || (vnni && outv[p][r] != expected)) return false;
        }
    return true;
}
} // namespace

struct G4Net::Impl {
    virtual ~Impl() = default;
    virtual void one(unsigned, G4Input, G4Output&, float*) const = 0;
    virtual void both(unsigned, const G4Input*, G4Output*, float* const*) const = 0;
};

template<int H, int S, int P, int V>
struct G4Net::Model final : Impl {
    Weights<H,S,P,V> weights;
    std::array<std::unique_ptr<QuantBlock<H>>, S+P+V> packed;
    bool vnni = G4Net::has_avxvnni(), screlu = true;

    void one(unsigned heads, G4Input in, G4Output& out, float* val) const override {
        forward<1>(weights, packed, vnni, screlu, heads, &in, &out, &val);
    }
    void both(unsigned heads, const G4Input* in, G4Output* out, float* const* val) const override {
        forward<2>(weights, packed, vnni, screlu, heads, in, out, val);
    }
};

G4Net::G4Net(int hidden, G4Quant quant, std::unique_ptr<Impl> impl)
    : hidden_(hidden), quant_(quant), impl_(std::move(impl)) {}
G4Net::~G4Net() = default;

bool G4Net::has_avxvnni() {
    return __builtin_cpu_supports("avxvnni");
}

std::unique_ptr<G4Net> G4Net::load(const std::filesystem::path& path, G4Quant quant) {
    std::ifstream file(path, std::ios::binary);
    auto header = G4_NET_HEADER;
    if (!read_header(file, G4_NET_MAGIC, header) ||
        (header[12] != 0 && header[12] != 1)) return {};
    const auto load_model = [&]<int H, int S, int P, int V>() -> std::unique_ptr<G4Net> {
        if (header != g4_net_header(H, S, P, V, header[12], header[14])) return {};
        auto model = std::make_unique_for_overwrite<Model<H,S,P,V>>();
        if (!read_weights(file, model->weights)) return {};
        model->screlu = header[12] == 0;
        if (quant == G4Quant::int8)
            for (int i = 0; i < S+P+V; ++i)
                model->packed[i] = std::make_unique<QuantBlock<H>>(model->weights.blocks[i]);
        return std::unique_ptr<G4Net>(new G4Net(H, quant, std::move(model)));
    };
    if (header[7] == 512) return load_model.operator()<512,2,2,2>();
    if (header[7] == 256) return load_model.operator()<256,3,0,0>();
    return {};
}

void G4Net::forward_full(G4Input in, G4Output& out, float* val) const {
    impl_->one(full, in, out, val);
}
void G4Net::forward_policy_only(G4Input in, G4Output& out) const {
    impl_->one(policy, in, out, nullptr);
}
void G4Net::forward_value_only(G4Input in, G4Output& out, float* val) const {
    impl_->one(value, in, out, val);
}
void G4Net::forward_both_full(const G4Input (&in)[2], G4Output (&out)[2], float* a, float* b) const {
    float* val[]{a, b};
    impl_->both(full, in, out, val);
}
void G4Net::forward_both_policy_only(const G4Input (&in)[2], G4Output (&out)[2]) const {
    impl_->both(policy, in, out, nullptr);
}
void G4Net::forward_both_value_only(const G4Input (&in)[2], G4Output (&out)[2], float* a, float* b) const {
    float* val[]{a, b};
    impl_->both(value, in, out, val);
}

struct G4QHead::Impl {
    virtual ~Impl() = default;
    virtual void evaluate(const float*, const float*, float (&)[18][18]) const = 0;
};

template<int H>
struct G4QHead::Model final : Impl {
    QProjection<H> projection;

    void evaluate(const float* h0, const float* h1, float (&q)[18][18]) const override {
        constexpr int low_rank_rows = QProjection<H>::low_rank_rows;
        float projected[2][QProjection<H>::rows];
        projection.evaluate(h0, h1, projected);
        const auto directional = [&](int seat, int i, int j) {
            const auto* a = projected[seat] + i * rank;
            const auto* b = projected[1 - seat] + low_rank_rows + j * rank;
            const float dot = reduce(_mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8),
                _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b))));
            return dot * 0.25f + projected[seat][2 * low_rank_rows + i] -
                projected[1 - seat][2 * low_rank_rows + G4_NUM_ACTIONS + j];
        };
        static_assert(rank == 16);
        for (int i = 0; i < 18; ++i)
            for (int j = 0; j < 18; ++j) {
                const float delta = 0.5f * (directional(0, i, j) - directional(1, j, i));
                q[i][j] = std::copysign(std::tanh(std::abs(delta)), delta);
            }
    }
};

G4QHead::G4QHead(int hidden_dim, std::unique_ptr<Impl> impl)
    : hidden_(hidden_dim), impl_(std::move(impl)) {}

G4QHead::~G4QHead() = default;

std::unique_ptr<G4QHead> G4QHead::load(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<std::int32_t, 4> header{};
    if (!read_header(file, G4_QMAT_MAGIC, header) || header[1] != 18 || header[2] != rank || header[3] != 0)
        return {};
    const auto load_model = [&]<int H>() -> std::unique_ptr<G4QHead> {
        static_assert(sizeof(QWeights<H>) == (2 * 18 * rank + 2 * 18) * (H + 1) * sizeof(float));
        auto raw = std::make_unique_for_overwrite<QWeights<H>>();
        if (!read_weights(file, *raw)) return {};
        auto model = std::make_unique_for_overwrite<Model<H>>();
        model->projection.pack(*raw);
        return std::unique_ptr<G4QHead>(new G4QHead(H, std::move(model)));
    };
    if (header[0] == 256) return load_model.operator()<256>();
    if (header[0] == 512) return load_model.operator()<512>();
    return {};
}

void G4QHead::evaluate(const float* h0, const float* h1, float (&q_seat0)[18][18]) const {
    impl_->evaluate(h0, h1, q_seat0);
}


bool g4_detail::verify_integer_dots() {
    return verify_dots<false,1,256>() && verify_dots<true,1,256>() &&
           verify_dots<false,2,512>() && verify_dots<true,2,512>();
}
} // namespace v4
