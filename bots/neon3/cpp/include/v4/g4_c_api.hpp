#pragma once

#include <cstdint>

#if defined(_WIN32) && defined(TT_G4_BUILD_DLL)
#define G4_EXPORT __declspec(dllexport)
#elif defined(_WIN32)
#define G4_EXPORT
#else
#define G4_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {
G4_EXPORT void v4_g4_get_constants(std::int32_t out[12]);
G4_EXPORT void* v4_g4_pool_create(std::int32_t num_envs, std::int32_t num_threads,
                                 std::int32_t default_cap, std::uint64_t master_seed);
G4_EXPORT void v4_g4_pool_destroy(void* handle);
G4_EXPORT void v4_g4_pool_set_curriculum(void* handle, float snap_prob, float synth_prob,
                                        float cap750_prob, float contempt_c);
G4_EXPORT void v4_g4_pool_reset_all(void* handle, std::uint64_t master_seed,
                                   float* out_self, float* out_bul, float* out_mask,
                                   std::uint8_t* out_natural, float* out_poses,
                                   float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
G4_EXPORT void v4_g4_pool_step_range_async(void* handle, std::int32_t start_env, std::int32_t end_env,
                                          const std::int32_t* actions,
                                          float* out_self, float* out_bul, float* out_mask,
                                          float* out_rewards, std::uint8_t* out_dones,
                                          std::uint8_t* out_truncs, std::int32_t* out_winners,
                                          std::uint8_t* out_natural, std::uint8_t* out_died_mask,
                                          float* out_poses,
                                          float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
G4_EXPORT void v4_g4_pool_wait(void* handle);
G4_EXPORT void v4_g4_pool_step(void* handle, const std::int32_t* actions,
                              float* out_self, float* out_bul, float* out_mask,
                              float* out_rewards, std::uint8_t* out_dones,
                              std::uint8_t* out_truncs, std::int32_t* out_winners,
                              std::uint8_t* out_natural, std::uint8_t* out_died_mask,
                              float* out_poses, float* out_v3_self, float* out_v3_bul, float* out_v3_mask);
G4_EXPORT void v4_g4_pool_scripted_actions_range(void* handle, std::int32_t seat, std::int32_t bot_kind,
                                                std::int32_t start_env, std::int32_t end_env,
                                                std::int32_t* out_actions);
G4_EXPORT void* v4_g4_net_load(const char* path, std::int32_t quant_mode);
G4_EXPORT void v4_g4_net_free(void* net);
G4_EXPORT void v4_g4_net_forward_batch(void* net, std::int32_t batch,
                                      const float* self, const float* bul, const float* mask,
                                      float* out_logits, float* out_wdl, float* out_legacy, float* out_emb_val);
}
#undef G4_EXPORT
