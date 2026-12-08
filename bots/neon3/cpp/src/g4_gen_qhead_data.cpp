#include "v4/g4_shard.hpp"

namespace {
using namespace v4;
using namespace v4::g4_m2h;

struct Options {
    ModelOptions model;
    std::filesystem::path out;
    int roots = 500000, threads = default_threads(), horizon = 16, stride = 2;
    int cap = G4_DEFAULT_ACTIVE_CAP;
    std::uint64_t seed = 20261122;
    double close_probability = 0.35;
};

Options parse(int argc, char** argv) {
    Options options;
    Args args(argc, argv);
    while (args.more()) {
        const auto flag = args.next();
        const auto val = [&] { return args.value(flag); };
        if (flag == "--weights") options.model.weights = utf8_path(val());
        else if (flag == "--rollout-weights") options.model.rollout = utf8_path(val());
        else if (flag == "--out") options.out = utf8_path(val());
        else if (flag == "--roots") options.roots = number<int>(val());
        else if (flag == "--threads") options.threads = number<int>(val());
        else if (flag == "--seed") options.seed = number<std::uint64_t>(val());
        else if (flag == "--horizon") options.horizon = number<int>(val());
        else if (flag == "--stride") options.stride = number<int>(val());
        else if (flag == "--close-prob") options.close_probability = number<double>(val());
        else if (flag == "--max-frames") options.cap = number<int>(val());
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    if (options.model.weights.empty() || options.out.empty() || options.roots < 1 ||
        options.threads < 1 || options.threads > 128 || options.horizon < 1 ||
        options.stride < 1 || options.cap < 1 || options.close_probability < 0 ||
        options.close_probability > 1)
        throw std::invalid_argument("Expected --weights, --out and valid Q-head collection options");
    return options;
}

Actions candidates(const float* logits, std::uint64_t& rng) {
    Actions list;
    rank_actions(list, 5, [&](int a) { return logits[a]; });
    while (list.size < q_candidates) {
        // Prefer as-yet unrepresented movement pairs, then explore either fire bit.
        Actions remaining;
        for (int a = 0; a < actions; ++a)
            if (!list.contains(a) && !list.contains(a ^ 1)) remaining.add(a);
        if (!remaining.size)
            for (int a = 0; a < actions; ++a)
                if (!list.contains(a)) remaining.add(a);
        list.add(remaining.keys[v3_uniform(rng, remaining.size)]);
    }
    return list;
}

void collect(const Node& node, const G4MazeExt& maze, const Models& models,
             const Options& options, std::uint64_t& rng, Shard& shard) {
    const int hidden = models.root->hidden_dim();
    G4SearchObservations obs;
    obs.extract(snapshot(maze.geometry(), node.state, node.referee.active_cap),
                maze, node.trackers, node.referee.active_ticks);
    const G4Input in[2]{obs.input(0), obs.input(1)};
    G4Output out[2];
    float emb[2][G4Net::max_hidden];
    models.root->forward_both_full(in, out, emb[0], emb[1]);
    for (int p = 0; p < 2; ++p)
        if (!finite(out[p].logits, actions) || !finite(emb[p], hidden))
            throw std::runtime_error("Invalid Q-head root policy or value embedding");
    const auto rows = candidates(out[0].logits, rng), cols = candidates(out[1].logits, rng);
    QDataLabels labels{};
    ClosedLoop loop(maze, models.policy(), models.leaf(), bool(models.rollout));
    for (int r = 0; r < q_candidates; ++r) {
        labels.rows[r] = rows.keys[r];
        labels.cols[r] = cols.keys[r];
        for (int c = 0; c < q_candidates; ++c) {
            const int k = r * q_candidates + c;
            Cell cell{node, {rows.keys[r], cols.keys[c]}, {}};
            if (!loop.advance(cell, options.horizon, options.stride, true, 0, 0, labels.q[k]))
                throw std::runtime_error("Invalid Q-head rollout value");
            labels.valid[k] = 1.0f;
        }
    }
    shard.write(emb, hidden, labels);
}

int explore(const float* logits, std::uint64_t& rng) {
    if (v3_unit(rng) < 0.05) return int(v3_uniform(rng, actions));
    Strategy logits_temp{};
    for (int a = 0; a < actions; ++a) logits_temp[a] = logits[a] / 0.3;
    return sample_strategy(softmax(logits_temp, actions), actions, v3_unit(rng));
}

inline constexpr int roots_per_job = 8;

void generate(const Options& options, const Models& models, int index, Shard& shard) {
    auto rng = job_seed(options.seed, index);
    auto retention = next_random(rng);
    int remaining = std::min(roots_per_job, options.roots - index * roots_per_job);
    G4Round round;
    for (int attempt = 0; remaining && attempt < 512; ++attempt) {
        start_game(round, rng, options.cap, options.close_probability);
        std::vector<Node> roots;
        roots.reserve(remaining);
        unsigned combat_frames = 0;
        tt::Events events;
        while (true) {
            const auto& frame = round.frame;
            if (close(frame) || frame.bullet_count > 0) {
                const auto slot = v3_uniform(retention, ++combat_frames);
                const Node node{round.state, round.referee, {round.trackers[0], round.trackers[1]}};
                if (int(roots.size()) < remaining) roots.push_back(node);
                else if (slot < roots.size()) roots[slot] = node;
            }
            G4SearchObservations obs;
            obs.extract(frame, round.maze, round.trackers, round.referee.active_ticks);
            const G4Input in[2]{obs.input(0), obs.input(1)};
            G4Output out[2];
            models.policy().forward_both_policy_only(in, out);
            if (!finite(out[0].logits, actions) || !finite(out[1].logits, actions))
                throw std::runtime_error("Invalid Q-head sampling policy");
            const int a = explore(out[0].logits, rng), b = explore(out[1].logits, rng);
            if (round.step(a, b, events).result.done || round.state.alive_count < 2) break;
        }
        for (const auto& root : roots) collect(root, round.maze, models, options, retention, shard);
        remaining -= int(roots.size());
    }
    if (remaining) throw std::runtime_error("Could not sample enough combat roots");
}
} // namespace

int main(int argc, char** argv) try {
    const auto options = parse(argc, argv);
    const Models models(options.model);
    prewarm_footprints();
    const int hidden = models.root->hidden_dim();
    Shard shard(options.out, qdata_magic, {hidden, q_candidates, G4_NUM_ACTIONS});
    const int jobs = (options.roots - 1) / roots_per_job + 1;
    parallel_jobs(jobs, options.threads, [&](int index) { generate(options, models, index, shard); });
    std::cout << "G4QDAT01 roots=" << shard.finish()
              << " record_bytes=" << sizeof(QDataLabels) + 2 * hidden * sizeof(float) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "gen-g4-qhead-data: " << error.what() << '\n';
    return 1;
}
