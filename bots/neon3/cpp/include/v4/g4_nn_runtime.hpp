#pragma once

#include "g4_schema.hpp"

#include <filesystem>
#include <memory>

namespace v4 {
enum class G4Quant { fp32, int8 };

struct G4Input {
    const float* self;
    const float* bullets;
    const float* mask;
};

struct G4Output {
    float logits[G4_NUM_ACTIONS];
    float wdl[G4_WDL_DIM];
    float legacy;
};

class G4Net {
public:
    static constexpr int max_hidden = 512;
    static std::unique_ptr<G4Net> load(const std::filesystem::path& path, G4Quant quant = G4Quant::int8);
    static bool has_avxvnni();
    ~G4Net();

    int hidden_dim() const { return hidden_; }
    G4Quant quant() const { return quant_; }

    // Value embeddings, when requested, contain hidden_dim() floats.
    // Selective execution writes only the requested head(s).
    void forward_full(G4Input in, G4Output& out, float* val = nullptr) const;
    void forward_policy_only(G4Input in, G4Output& out) const;
    void forward_value_only(G4Input in, G4Output& out, float* val = nullptr) const;
    void forward_both_full(const G4Input (&in)[2], G4Output (&out)[2],
                           float* val0 = nullptr, float* val1 = nullptr) const;
    void forward_both_policy_only(const G4Input (&in)[2], G4Output (&out)[2]) const;
    void forward_both_value_only(const G4Input (&in)[2], G4Output (&out)[2],
                                 float* val0 = nullptr, float* val1 = nullptr) const;

private:
    struct Impl;
    template<int H, int S, int P, int V> struct Model;
    G4Net(int hidden, G4Quant quant, std::unique_ptr<Impl> impl);
    int hidden_;
    G4Quant quant_;
    std::unique_ptr<Impl> impl_;
};

class G4QHead {
public:
    static constexpr int rank = 16;
    static std::unique_ptr<G4QHead> load(const std::filesystem::path& path);
    ~G4QHead();

    int hidden_dim() const { return hidden_; }
    void evaluate(const float* h0, const float* h1, float (&q)[G4_NUM_ACTIONS][G4_NUM_ACTIONS]) const;

private:
    struct Impl;
    template<int H> struct Model;
    G4QHead(int hidden, std::unique_ptr<Impl> impl);
    int hidden_;
    std::unique_ptr<Impl> impl_;
};

namespace g4_detail {
bool verify_integer_dots();
}
} // namespace v4
