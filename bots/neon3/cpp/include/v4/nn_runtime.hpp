#pragma once

#include "schema.hpp"
#include <memory>

namespace v4 {
template<int Out, int In> struct Linear {
    std::array<float, Out * In> weight;
    std::array<float, Out> bias;
};

struct LayerNorm {
    std::array<float, HIDDEN_DIM> weight, bias;
};

struct Residual {
    LayerNorm norm;
    Linear<HIDDEN_DIM, HIDDEN_DIM> fc1, fc2;
};

using Hidden = std::array<float, HIDDEN_DIM>;
using BulletHidden = std::array<float, BULLET_HIDDEN>;
using BulletStage = std::array<BulletHidden, MAX_BULLETS>;

// Intermediate values for numerical parity tests.
struct ForwardTrace {
    BulletStage bullet_fc1, bullet_act1, bullet_fc2, bullet_act2;
    std::array<float, NET_INPUT> joined;
    Hidden input_fc, input_norm, input_act;
    struct Block {
        Hidden norm, fc1, act, fc2, output;
    };
    std::array<Block, 2> blocks;
    Hidden output_norm;
};

struct Net {
    Linear<BULLET_HIDDEN, BULLET_DIM> bullet_fc1;
    Linear<BULLET_HIDDEN, BULLET_HIDDEN> bullet_fc2;
    Linear<HIDDEN_DIM, NET_INPUT> input_fc;
    LayerNorm input_norm;
    std::array<Residual, 2> residual;
    LayerNorm output_norm;
    Linear<NUM_ACTIONS, HIDDEN_DIM> policy;
    Linear<1, HIDDEN_DIM> value;

    static std::unique_ptr<Net> load(const char* path);

    void forward(const float* self, const float* bullets, const float* mask,
                 float* logits, float* values) const;
    void forward_traced(const float* self, const float* bullets, const float* mask,
                        float* logits, float* values, ForwardTrace& trace) const;
};

inline constexpr int NET_PARAMETERS = 334227;
static_assert(sizeof(Net) == NET_PARAMETERS * sizeof(float));
} // namespace v4
