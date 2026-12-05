#include "v4/g4_m2h_cli.hpp"

namespace {
using namespace v4;
using namespace v4::g4_m2h;

struct Options {
    ModelOptions model;
    M2HConfig search;
    int cap = G4_DEFAULT_ACTIVE_CAP;
    bool dump_stats = false;
};

Options parse(int argc, char** argv) {
    Options options;
    auto& cfg = options.search;
    auto& model = options.model;
    Args args(argc, argv);
    while (args.more()) {
        const auto flag = args.next();
        const auto val = [&] { return args.value(flag); };
        if (flag == "--weights" || flag == "-w") model.weights = utf8_path(val());
        else if (flag == "--weights2") model.weights2 = utf8_path(val());
        else if (flag == "--weights3") model.weights3 = utf8_path(val());
        else if (flag == "--rollout-weights") model.rollout = utf8_path(val());
        else if (flag == "--qhead") model.qhead = utf8_path(val());
        else if (flag == "--quant") model.leaf_quant = quant(val());
        else if (flag == "--root-quant") model.root_quant = quant(val());
        else if (flag == "--pure") cfg.pure = true;
        else if (flag == "--hysteresis") cfg.hysteresis = true;
        else if (flag == "--dump-stats") options.dump_stats = true;
        else if (flag == "--soft-ms") cfg.soft_ms = number<double>(val());
        else if (flag == "--hard-ms") cfg.hard_ms = number<double>(val());
        else if (flag == "--critic-margin") cfg.critic_margin = number<double>(val());
        else if (flag == "--prior-c") cfg.prior_c = number<double>(val());
        else if (flag == "--worst-w") cfg.worst_w = number<double>(val());
        else if (flag == "--hyst-margin") cfg.hyst_margin = number<double>(val());
        else if (flag == "--contempt") cfg.contempt = number<float>(val());
        else if (flag == "--contempt-late") cfg.contempt_late = number<float>(val());
        else if (flag == "--max-frames") options.cap = number<int>(val());
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    if (model.weights.empty() || options.cap < 1)
        throw std::invalid_argument("Expected --weights <V4NET004> and a positive active cap");
    cfg.validate();
    return options;
}

int mask_to_action(int mask) {
    const int throttle = int(bool(mask & tt::forward)) - int(bool(mask & tt::backup));
    const int turn = int(bool(mask & tt::turn_right)) - int(bool(mask & tt::turn_left));
    return encode_action(throttle, turn, mask & tt::fire);
}

int serve(const Options& options) {
    const Models models(options.model);
    prewarm_footprints();
    G4Round round;
    auto searcher = models.searcher(options.search);
    M2HStats stats;
    int seat = -1;
    bool done = false;
    std::optional<int> last_mask;
    for (std::string op; std::cin >> op;) {
        if (op == "start") {
            std::uint32_t seed;
            if (!(std::cin >> seed >> seat) || seat < 0 || seat > 1) return 2;
            round.begin(seed, options.cap, options.search.contempt);
            searcher.reset();
            done = false;
            last_mask.reset();
            std::cout << "ready\n" << std::flush;
        } else if (op == "act" && seat >= 0) {
            if (!last_mask) {
                if (done) last_mask = 0;
                else {
                    const auto decision = searcher.choose(round.frame, round.maze, round.trackers[seat],
                                                          seat, round.referee.active_ticks);
                    last_mask = int(action_bits(decision.action));
                    if (options.dump_stats) stats.record(decision);
                }
            }
            std::cout << *last_mask << '\n' << std::flush;
        } else if (op == "step" && seat >= 0) {
            int a, b;
            if (!(std::cin >> a >> b) || a < 0 || a > 31 || b < 0 || b > 31) return 2;
            if (!done) {
                tt::Events events;
                done = round.step(tt::Input(a), tt::Input(b), mask_to_action(a), mask_to_action(b), events).result.done;
            }
            last_mask.reset();
        } else if (op == "quit") {
            break;
        } else {
            return 2;
        }
    }
    if (options.dump_stats) print_stats(std::cerr, stats);
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    return serve(parse(argc, argv));
} catch (const std::exception& error) {
    std::cerr << "serve-v4-g4: " << error.what() << '\n';
    return 2;
}
