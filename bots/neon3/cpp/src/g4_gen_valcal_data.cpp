#include "v4/g4_shard.hpp"

namespace {
using namespace v4;
using namespace v4::g4_m2h;

struct Options {
    ModelOptions model;
    M2HConfig search;
    std::filesystem::path out;
    int games = 40000, threads = default_threads(), sample_every = 4, cap = 0;
    std::uint64_t seed = 20261122;
    double close_probability = 0.35, cap750_probability = 0.65;
};

Options parse(int argc, char** argv) {
    Options options;
    Args args(argc, argv);
    while (args.more()) {
        const auto flag = args.next();
        const auto val = [&] { return args.value(flag); };
        if (flag == "--weights") options.model.weights = utf8_path(val());
        else if (flag == "--rollout-weights") options.model.rollout = utf8_path(val());
        else if (flag == "--qhead") options.model.qhead = utf8_path(val());
        else if (flag == "--out") options.out = utf8_path(val());
        else if (flag == "--games") options.games = number<int>(val());
        else if (flag == "--threads") options.threads = number<int>(val());
        else if (flag == "--seed") options.seed = number<std::uint64_t>(val());
        else if (flag == "--pure") options.search.pure = true;
        else if (flag == "--soft-ms") options.search.soft_ms = number<double>(val());
        else if (flag == "--hard-ms") options.search.hard_ms = number<double>(val());
        else if (flag == "--sample-every") options.sample_every = number<int>(val());
        else if (flag == "--close-prob") options.close_probability = number<double>(val());
        else if (flag == "--cap750-prob") options.cap750_probability = number<double>(val());
        else if (flag == "--max-frames") options.cap = number<int>(val());
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    if (options.model.weights.empty() || options.out.empty() || options.games < 1 ||
        options.threads < 1 || options.threads > 128 || options.sample_every < 1 ||
        options.cap < 0 || options.cap > 65535 || options.close_probability < 0 ||
        options.close_probability > 1 || options.cap750_probability < 0 || options.cap750_probability > 1)
        throw std::invalid_argument("Expected --weights, --out and valid ValCal collection options");
    options.search.validate();
    return options;
}

ValCalRecord sample(G4Input obs, const M2HDecision& decision, bool is_close, int ply) {
    ValCalRecord record{};
    std::copy_n(obs.self, G4_SELF_DIM, record.self);
    std::copy_n(obs.bullets, G4_MAX_BULLETS * G4_BULLET_DIM, record.bullets);
    std::copy_n(obs.mask, G4_MAX_BULLETS, record.mask);
    if (!finite(record.self, G4_SELF_DIM) || !finite(record.bullets, G4_MAX_BULLETS * G4_BULLET_DIM) ||
        !finite(record.mask, G4_MAX_BULLETS))
        throw std::runtime_error("Non-finite ValCal observation");
    record.search_value = decision.search_value;
    record.is_searched = std::uint8_t(decision.searched());
    record.is_close = std::uint8_t(is_close);
    record.ply = std::uint16_t(ply);
    return record;
}

void generate(const Options& options, const Models& models, int index, Shard& shard) {
    auto rng = job_seed(options.seed, index);
    const int cap = options.cap ? options.cap : (v3_unit(rng) < options.cap750_probability ? 750 : 900);
    G4Round round;
    start_game(round, rng, cap, options.close_probability);
    auto first = models.searcher(options.search), second = models.searcher(options.search);
    M2HSearcher* searchers[]{&first, &second};
    std::vector<ValCalRecord> records;
    const int start = round.referee.active_ticks;
    records.reserve(2 * (1 + (cap - start) / options.sample_every));
    tt::Events events;
    V3Step step;
    do {
        const auto& frame = round.frame;
        const int ply = round.referee.active_ticks;
        const bool keep = round.state.alive_count == 2 && (ply - start) % options.sample_every == 0;
        Joint joint{IDLE_ACTION, IDLE_ACTION};
        for (int seat = 0; seat < 2; ++seat) {
            if (!frame.tanks[seat].alive) continue;
            G4SearchObservations obs;
            const auto d = searchers[seat]->choose(frame, round.maze, round.trackers[seat], seat, ply,
                                                   keep ? &obs : nullptr);
            if (!d.valid || !std::isfinite(d.search_value)) throw std::runtime_error("Invalid M2-H value in ValCal");
            joint[seat] = d.action;
            if (keep) records.push_back(sample(obs.input(seat), d, close(frame), ply));
        }
        step = round.step(joint[0], joint[1], events);
    } while (!step.result.done);

    const int winner = step.result.winner;
    for (std::size_t i = 0; i < records.size(); ++i) {
        const int label = winner == int(i % 2) ? 0 : (winner == 0 || winner == 1 ? 2 : 1);
        records[i].wdl_target[label] = 1.0f;
    }
    shard.write(records);
}
} // namespace

int main(int argc, char** argv) try {
    const auto options = parse(argc, argv);
    const Models models(options.model);
    prewarm_footprints();
    Shard shard(options.out, valcal_magic, {G4_SELF_DIM, G4_MAX_BULLETS, G4_BULLET_DIM});
    parallel_jobs(options.games, options.threads, [&](int index) { generate(options, models, index, shard); });
    std::cout << "G4VCAL01 games=" << options.games << " records=" << shard.finish()
              << " record_bytes=" << sizeof(ValCalRecord) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "gen-g4-valcal-data: " << error.what() << '\n';
    return 1;
}
