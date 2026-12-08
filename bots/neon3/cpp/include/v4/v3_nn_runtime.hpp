#pragma once

#include "nn_runtime.hpp"
#include "v3_schema.hpp"

namespace v4 {
static_assert(V3_HIDDEN_DIM == HIDDEN_DIM && V3_BULLET_HIDDEN == BULLET_HIDDEN);

struct V3Net {
    Linear<V3_BULLET_HIDDEN, V3_BULLET_DIM> bullet_fc1;
    Linear<V3_BULLET_HIDDEN, V3_BULLET_HIDDEN> bullet_fc2;
    Linear<V3_HIDDEN_DIM, V3_NET_INPUT> input_fc;
    LayerNorm input_norm;
    std::array<Residual, V3_RES_BLOCKS> residual;
    LayerNorm output_norm;
    Linear<V3_NUM_ACTIONS, V3_HIDDEN_DIM> policy;
    Linear<V3_WDL_DIM, V3_HIDDEN_DIM> val_wdl;
    Linear<1, V3_HIDDEN_DIM> val_legacy;

    static std::unique_ptr<V3Net> load(const char* path);
    void forward(const float* self, const float* bullets, const float* mask,
                 float* logits, float* wdl, float* legacy) const;
};

static_assert(sizeof(V3Net) == V3_NET_PARAMETERS * sizeof(float));
} // namespace v4
