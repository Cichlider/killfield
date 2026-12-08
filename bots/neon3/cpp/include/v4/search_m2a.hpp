#pragma once

#include "nn_runtime.hpp"
#include "settling_witness.hpp"
#include "vec_env.hpp"

#include <optional>
#include <random>

namespace v4 {
struct SearchBudget {
    double soft_ms = 10.0, hard_ms = 12.0;
    bool pass2 = true;
};

struct SearchDecision {
    int action = IDLE_ACTION;
    bool pass1 = false, pass2 = false;
    bool witness = false, witness_reused = false;
    double dual_gap = 0.0, matrix_lower = -1.0;
    std::optional<double> all_columns_lower;
    int checked_columns = 0;
};

namespace m2a {
inline SeatTracker public_tracker(const PublicFrame& frame, const SeatTracker& history, int seat) {
    SeatTracker tracker;
    tracker.has_prev = history.has_prev;
    std::copy_n(history.prev, 2, tracker.prev);
    tracker.first_death_frame = history.first_death_frame;
    for (int i = 0; tracker.has_prev && i < frame.bullet_count; ++i) {
        const auto& b = frame.bullets[i];
        if (b.owner == 1 - seat && b.lifetime == 250) tracker.opp_fired_last_frame = true;
    }
    return tracker;
}

struct Evaluation {
    std::array<float, SELF_DIM> features;
    std::array<float, NUM_ACTIONS> logits;
    float value;

    int best() const {
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};

inline Evaluation evaluate(const PublicFrame& frame, const MazeCache& maze,
                           const detail::Ballistics& ballistics, const SeatTracker& tracker,
                           const Net& net, int seat) {
    Evaluation result;
    float bullets[MAX_BULLETS * BULLET_DIM], mask[MAX_BULLETS];
    extract_features(frame, maze, ballistics, tracker, seat, result.features.data(), bullets, mask);
    net.forward(result.features.data(), bullets, mask, result.logits.data(), &result.value);
    return result;
}

struct LeafEvaluation {
    float value; // Always oriented to physical seat 0.
    int next[2];
};

inline LeafEvaluation evaluate_leaf(const PublicFrame& frame, const MazeCache& maze,
                                    const SeatTracker& history, const Net& net) {
    const detail::Ballistics ballistics(frame, maze.geometry());
    const auto first = evaluate(frame, maze, ballistics, public_tracker(frame, history, 0), net, 0);
    const auto second = evaluate(frame, maze, ballistics, public_tracker(frame, history, 1), net, 1);
    return {std::clamp(0.5f * (first.value - second.value), -1.0f, 1.0f),
            {first.best(), second.best()}};
}

inline float symmetric_value(const PublicFrame& frame, const MazeCache& maze,
                             const SeatTracker& history, const Net& net, int seat) {
    const auto leaf = evaluate_leaf(frame, maze, history, net);
    return seat == 0 ? leaf.value : -leaf.value;
}

struct Actions {
    std::array<int, NUM_ACTIONS> keys{};
    int size = 0;

    int index(int a) const {
        return int(std::find(keys.begin(), keys.begin() + size, a) - keys.begin());
    }
    bool contains(int a) const { return index(a) != size; }
    void add(int a) {
        if (!contains(a)) keys[size++] = a;
    }
};

inline Actions candidates(const Evaluation& root) {
    std::array<int, NUM_ACTIONS> order;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 4, order.end(), [&](int a, int b) {
        return root.logits[a] == root.logits[b] ? a < b : root.logits[a] > root.logits[b];
    });
    Actions result;
    for (int i = 0; i < 4; ++i) result.add(order[i]);
    int dodge = IDLE_ACTION;
    for (int a = 0; a < NUM_ACTIONS; a += 2) {
        const float survival = root.features[DODGE_9 + a / 2];
        const float best = root.features[DODGE_9 + dodge / 2];
        if (survival > best || (survival == best && root.logits[a] > root.logits[dodge])) dodge = a;
    }
    result.add(dodge);
    return result;
}

struct MatrixSearch {
    static constexpr int short_horizon = 8, max_rows = 7;
    struct Cell {
        tt::State midpoint;
        int next[2];
        float value;
        bool ready = false;
    };

    const PublicFrame& frame;
    const MazeCache& maze;
    const Net& net;
    int seat;
    SearchDeadline hard;
    tt::Simulator sim;
    tt::State initial;
    Cell first[max_rows][NUM_ACTIONS];
    double longest_cell_ms = 0.0;

    MatrixSearch(const PublicFrame& frame, const MazeCache& maze, const SeatTracker& tracker,
                 const Net& net, int seat, SearchDeadline hard)
        : frame(frame), maze(maze), net(net), seat(seat), hard(hard),
          initial(public_hypothesis(frame, maze, tracker, seat)) {
        sim.bind(&maze.geometry());
    }

    bool time_for_leaf() const {
        return SearchClock::now() + std::chrono::microseconds(220) < hard;
    }

    bool settle(tt::State& state) {
        const int survivor = state.tanks[0].alive ? 0 : 1;
        const double near = 0.65 * frame.scale;
        while (tt::phase(state) == tt::Phase::settling) {
            if (SearchClock::now() >= hard) return false;
            auto best = state;
            detail::survivor_step(sim, best, survivor, IDLE_ACTION);
            const bool threatened = state.alive_count == 1 && state.bullet_count > 0 &&
                (!best.tanks[survivor].alive || detail::nearest_threat_sq(best, survivor) < near * near);
            if (threatened) {
                double clearance = best.tanks[survivor].alive
                    ? detail::nearest_threat_sq(best, survivor) : -1.0;
                for (int move = 0; move < NUM_ACTIONS; move += 2) {
                    if (move == IDLE_ACTION) continue;
                    auto trial = state;
                    detail::survivor_step(sim, trial, survivor, move);
                    if (!trial.tanks[survivor].alive) continue;
                    const double distance = detail::nearest_threat_sq(trial, survivor);
                    if (distance > clearance) {
                        best = trial;
                        clearance = distance;
                    }
                }
            }
            state = best;
        }
        return true;
    }

    bool segment(tt::State& state, const int (&actions)[2], float& value, int (*next)[2]) {
        SeatTracker history;
        for (int t = 0; t < short_horizon && tt::phase(state) == tt::Phase::playing; ++t) {
            if (SearchClock::now() >= hard) return false;
            if (t == short_horizon - 1) {
                history.has_prev = true;
                for (int p = 0; p < 2; ++p) {
                    const auto& tank = state.tanks[p];
                    history.prev[p] = {tank.x, tank.y, tank.rotation};
                }
            }
            const int mask = t == 0 ? -1 : ~1; // Hold movement and release fire after tick one.
            detail::exact_step(sim, state, actions[0] & mask, actions[1] & mask);
        }
        if (!settle(state)) return false;
        if (tt::phase(state) == tt::Phase::frozen) {
            value = float(int(state.tanks[seat].alive) - int(state.tanks[1 - seat].alive));
            return true;
        }
        if (!time_for_leaf()) return false;
        const auto leaf = evaluate_leaf(snapshot(maze.geometry(), state, frame.max_frames),
                                        maze, history, net);
        value = seat == 0 ? leaf.value : -leaf.value;
        if (next) std::copy_n(leaf.next, 2, *next);
        return SearchClock::now() < hard;
    }

    bool cell(int row, int own, int opp, bool deep, float& result) {
        const auto started = SearchClock::now();
        if (started >= hard) return false;
        auto& c = first[row][opp];
        if (!c.ready) {
            c.midpoint = initial;
            const int actions[2] = {seat == 0 ? own : opp, seat == 0 ? opp : own};
            if (!segment(c.midpoint, actions, c.value, &c.next)) return false;
            c.ready = true;
        }
        result = c.value;
        if (deep && tt::phase(c.midpoint) == tt::Phase::playing) {
            auto state = c.midpoint;
            if (!segment(state, c.next, result, nullptr)) return false;
        }
        const double elapsed = std::chrono::duration<double, std::milli>(SearchClock::now() - started).count();
        longest_cell_ms = std::max(longest_cell_ms, elapsed);
        return true;
    }
};

inline Actions critical_actions(const Actions& keys, const PayoffMatrix& matrix,
                                const NashSolution& nash, bool row_player) {
    std::array<int, NUM_ACTIONS> order;
    std::iota(order.begin(), order.end(), 0);
    Strategy response{};
    for (int i = 0; i < matrix.rows; ++i)
        for (int j = 0; j < matrix.cols; ++j)
            if (row_player) response[i] += matrix.q[i][j] * nash.tau[j];
            else response[j] -= nash.sigma[i] * matrix.q[i][j];
    const auto& weight = row_player ? nash.sigma : nash.tau;
    const int count = std::min(4, keys.size);
    std::partial_sort(order.begin(), order.begin() + count, order.begin() + keys.size,
                      [&](int a, int b) {
        if (weight[a] != weight[b]) return weight[a] > weight[b];
        if (response[a] != response[b]) return response[a] > response[b];
        return a < b;
    });
    Actions result;
    for (int i = 0; i < count; ++i) result.add(keys.keys[order[i]]);
    return result;
}
} // namespace m2a

class SearchM2A {
    std::mt19937_64 random_;
    SettlingWitness settling_;

public:
    explicit SearchM2A(std::uint64_t seed = 20261121) : random_(seed) {}
    void reset() { settling_.reset(); }

    SearchDecision choose(const PublicFrame& frame, const MazeCache& maze, const SeatTracker& tracker,
                          const Net& net, int seat, SearchBudget budget = {}) {
        const auto started = SearchClock::now();
        const auto deadline = [&](double ms) {
            return started + std::chrono::duration_cast<SearchClock::duration>(
                std::chrono::duration<double, std::milli>(ms));
        };
        const auto hard = deadline(budget.hard_ms), soft = deadline(budget.soft_ms);
        SearchDecision decision;
        if (!frame.tanks[seat].alive) return decision;
        if (!frame.tanks[1 - seat].alive) {
            const auto witness = settling_.choose(frame, maze, tracker, seat, std::min(soft, hard));
            decision.action = witness.action;
            decision.witness = witness.proved;
            decision.witness_reused = witness.reused;
            return decision;
        }
        settling_.reset();

        const detail::Ballistics ballistics(frame, maze.geometry());
        const auto opponent_history = m2a::public_tracker(frame, tracker, 1 - seat);
        const auto own_eval = m2a::evaluate(frame, maze, ballistics, tracker, net, seat);
        decision.action = own_eval.best();
        if (SearchClock::now() >= std::min(soft, hard)) return decision;
        const auto opp_eval = m2a::evaluate(frame, maze, ballistics, opponent_history, net, 1 - seat);
        auto rows = m2a::candidates(own_eval);
        auto cols = m2a::candidates(opp_eval);
        if (own_eval.features[SELF_AIM_HITS_OPP] && !own_eval.features[SELF_AIM_SELF_SUICIDE])
            rows.add(IDLE_ACTION + 1);
        rows.add(tactical_action(frame, maze, tracker, seat));
        cols.add(tactical_action(frame, maze, opponent_history, 1 - seat));

        m2a::MatrixSearch search(frame, maze, tracker, net, seat, hard);
        PayoffMatrix matrix{rows.size, cols.size};
        for (int i = 0; i < rows.size; ++i)
            for (int j = 0; j < cols.size; ++j)
                if (SearchClock::now() >= soft ||
                    !search.cell(i, rows.keys[i], cols.keys[j], false, matrix.q[i][j])) return decision;

        auto solution = solve_nash(matrix, hard);
        if (solution.dual_gap >= NASH_GAP || SearchClock::now() >= hard) return decision;
        const auto publish = [&] {
            decision.action = rows.keys[sample_strategy(solution.sigma, rows.size, random_)];
            decision.dual_gap = solution.dual_gap;
            decision.matrix_lower = solution.lower;
        };
        decision.pass1 = true;
        publish();

        // Close opponents get an early check for direct aim and idle at H1.
        const auto& a = frame.tanks[seat];
        const auto& b = frame.tanks[1 - seat];
        if (std::hypot(a.x - b.x, a.y - b.y) < 2.5 * frame.scale) {
            for (int key : {IDLE_ACTION + 1, IDLE_ACTION}) {
                if (cols.contains(key)) continue;
                const auto remaining = std::chrono::duration<double, std::milli>(soft - SearchClock::now()).count();
                if (remaining < 1.5 * search.longest_cell_ms * rows.size + 0.25) break;
                PayoffMatrix expanded = matrix;
                double expected = 0.0;
                bool complete = true;
                for (int i = 0; i < rows.size; ++i) {
                    float& value = expanded.q[i][cols.size];
                    if (!search.cell(i, rows.keys[i], key, false, value)) {
                        complete = false;
                        break;
                    }
                    expected += solution.sigma[i] * value;
                }
                if (!complete) break;
                if (expected >= solution.lower - NASH_GAP) continue;
                ++expanded.cols;
                const auto refined = solve_nash(expanded, hard);
                if (refined.dual_gap >= NASH_GAP || SearchClock::now() >= hard) break;
                cols.add(key);
                matrix = expanded;
                solution = refined;
                publish();
            }
        }

        // Keep original row indices for the H1 midpoint cache after row reduction.
        const auto original_rows = rows;
        if (budget.pass2) {
            auto deeper_rows = m2a::critical_actions(rows, matrix, solution, true);
            auto deeper_cols = m2a::critical_actions(cols, matrix, solution, false);
            const auto now = SearchClock::now();
            const double remaining = std::chrono::duration<double, std::milli>(hard - now).count();
            if (now < soft &&
                remaining > 1.5 * search.longest_cell_ms * deeper_rows.size * deeper_cols.size + 0.25) {
                PayoffMatrix deep{deeper_rows.size, deeper_cols.size};
                bool full = true;
                for (int i = 0; i < deep.rows && full; ++i) {
                    const int own = deeper_rows.keys[i];
                    const int original = original_rows.index(own);
                    for (int j = 0; j < deep.cols && full; ++j)
                        full = search.cell(original, own, deeper_cols.keys[j], true, deep.q[i][j]);
                }
                if (full && SearchClock::now() < hard) {
                    const auto deeper = solve_nash(deep, hard);
                    if (deeper.dual_gap < NASH_GAP && SearchClock::now() < hard) {
                        decision.pass2 = true;
                        rows = deeper_rows;
                        cols = deeper_cols;
                        solution = deeper;
                        publish();
                    }
                }
            }
        }

        // Check omitted legal columns against the delivered mixture at its own
        // horizon. A full-action lower bound exists only if every column was checked.
        double lower = solution.lower;
        decision.checked_columns = cols.size;
        for (int key = 0; key < NUM_ACTIONS; ++key) {
            if (cols.contains(key)) continue;
            double expected = 0.0;
            for (int i = 0; i < rows.size; ++i) {
                if (solution.sigma[i] == 0.0) continue;
                const int own = rows.keys[i];
                const int original = original_rows.index(own);
                float value = 0.0f;
                if (SearchClock::now() >= soft ||
                    !search.cell(original, own, key, decision.pass2, value)) return decision;
                expected += solution.sigma[i] * value;
            }
            lower = std::min(lower, expected);
            ++decision.checked_columns;
        }
        decision.all_columns_lower = lower;
        return decision;
    }
};
} // namespace v4
