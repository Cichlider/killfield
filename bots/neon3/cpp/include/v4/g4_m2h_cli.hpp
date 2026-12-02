#pragma once

#include "g4_search_m2h.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace v4::g4_m2h {
template<class T>
T number(std::string_view text) {
    T result{};
    const auto [end, error] = std::from_chars(text.begin(), text.end(), result);
    if (error != std::errc{} || end != text.end() || !std::isfinite(result))
        throw std::invalid_argument("Invalid number: " + std::string(text));
    return result;
}

class Args {
public:
    Args(int argc, char** argv) : argc_(argc), argv_(argv) {}
    bool more() const { return index_ + 1 < argc_; }
    std::string_view next() { return argv_[++index_]; }
    std::string_view value(std::string_view flag) {
        if (!more() || std::string_view(argv_[index_ + 1]).starts_with("--"))
            throw std::invalid_argument("Missing value for " + std::string(flag));
        return next();
    }
private:
    int argc_, index_ = 0;
    char** argv_;
};

inline G4Quant quant(std::string_view mode) {
    if (mode == "int8") return G4Quant::int8;
    if (mode == "fp32") return G4Quant::fp32;
    throw std::invalid_argument("Expected int8 or fp32");
}

inline std::filesystem::path utf8_path(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

inline std::unique_ptr<G4Net> load_net(const std::filesystem::path& path, G4Quant mode) {
    auto net = G4Net::load(path, mode);
    if (!net) throw std::runtime_error("Could not load V4NET004 weights: " + path.string());
    return net;
}

struct ModelOptions {
    std::filesystem::path weights, weights2, weights3, rollout, qhead;
    G4Quant root_quant = G4Quant::fp32, leaf_quant = G4Quant::int8;
};

struct Models {
    std::unique_ptr<G4Net> root, value, rollout, root2, root3;
    std::unique_ptr<G4QHead> qhead;

    explicit Models(const ModelOptions& args) {
        root = load_net(args.weights, args.root_quant);
        if (args.leaf_quant != args.root_quant) value = load_net(args.weights, args.leaf_quant);
        if (!args.rollout.empty()) {
            rollout = load_net(args.rollout, args.leaf_quant);
            if (rollout->hidden_dim() != 256) throw std::invalid_argument("V4-FastRoll requires hidden width 256");
        }
        if (!args.weights2.empty()) root2 = load_net(args.weights2, args.root_quant);
        if (!args.weights3.empty()) root3 = load_net(args.weights3, args.root_quant);
        if (!args.qhead.empty()) {
            qhead = G4QHead::load(args.qhead);
            if (!qhead || qhead->hidden_dim() != root->hidden_dim())
                throw std::invalid_argument("Expected V4QMAT02 weights with matching primary width");
        }
    }

    const G4Net& leaf() const { return value ? *value : *root; }
    const G4Net& policy() const { return rollout ? *rollout : leaf(); }

    M2HSearcher searcher(const M2HConfig& config) const {
        return M2HSearcher(*root, leaf(), config, rollout.get(), qhead.get(), root2.get(), root3.get());
    }
};

inline void print_stats(std::ostream& stream, const M2HStats& stats) {
    const auto s = stats.summarize();
    const auto n = stats.latency.size();
    const auto pct = [n](std::size_t count) { return n ? 100.0 * count / n : 0.0; };
    stream << std::fixed << std::setprecision(3)
           << "frames=" << n << " P50=" << s.p50 << " P95=" << s.p95 << " P99=" << s.p99
           << " P99.9=" << s.p999 << " MAX=" << s.max << " ms >=20ms=" << stats.over_20
           << " stage1=" << pct(stats.completed[0]) << "% stage2=" << pct(stats.completed[1])
           << "% stage3=" << pct(stats.completed[2]) << "% fast-path=" << pct(stats.fast_path)
           << "% witness=" << pct(stats.witness) << "% witness-reused=" << pct(stats.witness_reused)
           << "% overrides=" << pct(stats.overrides) << "% invalid=" << stats.invalid << '\n';
}
} // namespace v4::g4_m2h
