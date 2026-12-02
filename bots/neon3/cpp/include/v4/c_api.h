#ifndef TT_V4_C_API_H
#define TT_V4_C_API_H

#include <stdint.h>

#if defined(_WIN32) && defined(TT_V4_BUILD_DLL)
#define V4_API __declspec(dllexport)
#elif defined(_WIN32)
#define V4_API __declspec(dllimport)
#else
#define V4_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Schema V2 constants, in order: 2, 100, 10, 20, 18, 256, 64. */
V4_API void v4_get_constants(int32_t* out_7_ints);
V4_API void* v4_pool_create(int32_t num_envs, int32_t num_threads,
                            int32_t max_frames, uint64_t master_seed);
V4_API void v4_pool_destroy(void* handle);

/* Buffers are contiguous [env][seat][...], with seats ordered 0, 1.
   Per seat: self[100], bullets[10][20], mask[10].
   A completed step reports the old round's result and the new round's Tick 0.
   Use one caller at a time per pool. Nonpositive max_frames selects 900. */
V4_API void v4_pool_reset_all(void* handle, uint64_t master_seed,
                              float* out_self, float* out_bullets, float* out_mask);
V4_API void v4_pool_step(void* handle, const int32_t* actions_n2,
                         float* out_self, float* out_bullets, float* out_mask,
                         float* out_rewards_n2, uint8_t* out_dones_n,
                         uint8_t* out_truncs_n, int32_t* out_winners_n);
/* Bot kinds: 0 random, 1 tracking, 2 tactical. */
V4_API void v4_pool_scripted_actions(void* handle, int32_t seat, int32_t bot_kind,
                                     int32_t* out_actions_n);

/* Loading accepts V4NET002 weights and returns NULL for unreadable or invalid files.
   Forward buffers are contiguous [batch][...]. Values are the affine head output. */
V4_API void* v4_net_load(const char* path);
V4_API void v4_net_free(void* net);
V4_API void v4_net_forward_batch(const void* net, int32_t batch,
                                 const float* self_b100, const float* bullets_b10x20,
                                 const float* mask_b10, float* out_logits_b18,
                                 float* out_values_b1);

#ifdef __cplusplus
}
#endif

#undef V4_API
#endif
