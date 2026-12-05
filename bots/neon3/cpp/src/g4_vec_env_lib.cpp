#define TT_G4_BUILD_DLL
#include "v4/g4_c_api.hpp"
#include "v4/g4_nn_runtime.hpp"
#include "v4/g4_vec_env.hpp"

#include <cstdio>

using v4::G4Net;
using v4::G4VecEnv;

namespace {
// The ABI has no status slot for void calls. Contain C++ exceptions at the
// boundary while making malformed requests and worker failures visible.
template<class F>
void with_pool(void* handle, F run) noexcept {
    if (!handle) return;
    try {
        run(*static_cast<G4VecEnv*>(handle));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Gen 4 pool: %s\n", e.what());
    } catch (...) {
        std::fputs("Gen 4 pool: unexpected failure\n", stderr);
    }
}
}

void v4_g4_get_constants(std::int32_t* out) {
    if (out) std::copy(v4::G4_SCHEMA_CONSTANTS.begin(), v4::G4_SCHEMA_CONSTANTS.end(), out);
}

void* v4_g4_pool_create(std::int32_t n, std::int32_t threads, std::int32_t cap, std::uint64_t seed) {
    try {
        return new G4VecEnv(n, threads, cap, seed);
    } catch (...) {
        return nullptr;
    }
}
void v4_g4_pool_destroy(void* handle) { delete static_cast<G4VecEnv*>(handle); }

void v4_g4_pool_set_curriculum(void* handle, float snap, float synth, float cap750, float contempt) {
    with_pool(handle, [&](auto& pool) { pool.set_curriculum(snap, synth, cap750, contempt); });
}

void v4_g4_pool_reset_all(void* handle, std::uint64_t seed, float* self, float* bul, float* mask,
                           std::uint8_t* natural, float* poses, float* v3_self, float* v3_bul, float* v3_mask) {
    with_pool(handle, [&](auto& pool) {
        pool.reset_all(seed, {self, bul, mask, natural, poses, v3_self, v3_bul, v3_mask});
    });
}

void v4_g4_pool_step_range_async(void* handle, std::int32_t start, std::int32_t end,
                                  const std::int32_t* actions, float* self, float* bul, float* mask,
                                  float* rewards, std::uint8_t* dones, std::uint8_t* truncs,
                                  std::int32_t* winners, std::uint8_t* natural, std::uint8_t* died,
                                  float* poses, float* v3_self, float* v3_bul, float* v3_mask) {
    with_pool(handle, [&](auto& pool) {
        pool.step_range_async(start, end, actions, {self, bul, mask, natural, poses, v3_self, v3_bul, v3_mask},
                              {rewards, dones, truncs, winners, died});
    });
}

void v4_g4_pool_wait(void* handle) { with_pool(handle, [](auto& pool) { pool.wait(); }); }

void v4_g4_pool_step(void* handle, const std::int32_t* actions, float* self, float* bul,
                     float* mask, float* rewards, std::uint8_t* dones, std::uint8_t* truncs,
                     std::int32_t* winners, std::uint8_t* natural, std::uint8_t* died,
                     float* poses, float* v3_self, float* v3_bul, float* v3_mask) {
    with_pool(handle, [&](auto& pool) {
        pool.step(actions, {self, bul, mask, natural, poses, v3_self, v3_bul, v3_mask},
                   {rewards, dones, truncs, winners, died});
    });
}

void v4_g4_pool_scripted_actions_range(void* handle, std::int32_t seat, std::int32_t kind,
                                        std::int32_t start, std::int32_t end, std::int32_t* out) {
    with_pool(handle, [&](auto& pool) { pool.scripted_actions_range(seat, kind, start, end, out); });
}

void* v4_g4_net_load(const char* path, std::int32_t mode) {
    if (!path || (mode != 0 && mode != 1)) return nullptr;
    try {
        const std::string_view bytes(path);
        const std::filesystem::path file(std::u8string(bytes.begin(), bytes.end()));
        return G4Net::load(file, mode == 0 ? v4::G4Quant::fp32 : v4::G4Quant::int8).release();
    } catch (...) {
        return nullptr;
    }
}
void v4_g4_net_free(void* net) { delete static_cast<G4Net*>(net); }

void v4_g4_net_forward_batch(void* net, std::int32_t batch, const float* self, const float* bul,
                              const float* mask, float* logits, float* wdl, float* legacy, float* val) {
    if (!net || !self || !bul || !mask || !logits || !wdl || !legacy) return;
    using namespace v4;
    const auto& model = *static_cast<G4Net*>(net);
    const auto input = [&](std::size_t i) -> G4Input {
        return {self + i*G4_SELF_DIM, bul + i*G4_MAX_BULLETS*G4_BULLET_DIM, mask + i*G4_MAX_BULLETS};
    };
    const auto embedding = [&](std::size_t i) { return val ? val + i*model.hidden_dim() : nullptr; };
    const auto save = [&](std::size_t i, const G4Output& out) {
        std::copy_n(out.logits, G4_NUM_ACTIONS, logits + i*G4_NUM_ACTIONS);
        std::copy_n(out.wdl, G4_WDL_DIM, wdl + i*G4_WDL_DIM);
        legacy[i] = out.legacy;
    };
    const std::size_t count = std::max(0, batch);
    std::size_t i = 0;
    for (; i+1 < count; i += 2) {
        const G4Input in[]{input(i), input(i+1)};
        G4Output out[2];
        model.forward_both_full(in, out, embedding(i), embedding(i+1));
        save(i, out[0]);
        save(i+1, out[1]);
    }
    if (i < count) {
        G4Output out;
        model.forward_full(input(i), out, embedding(i));
        save(i, out);
    }
}
