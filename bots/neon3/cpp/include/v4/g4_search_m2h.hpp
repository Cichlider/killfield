#pragma once

#include "g4_nn_runtime.hpp"
#include "g4_vec_env.hpp"
#include "search_m2a.hpp"
#include "settling_witness_v2.hpp"

#include <optional>

namespace v4 {
struct M2HConfig {
    double soft_ms = 16.0, hard_ms = 18.5;
    double critic_margin = 0.08, prior_c = 0.03, worst_w = 0.25, qre_w = 0.65;
    bool pure = false, hysteresis = false;
    double hyst_margin = 0.30;
    float contempt = 0.0f, contempt_late = 0.0f;
    int stage1_rows = 5, stage1_cols = 4, stage1_horizon = 4, stage1_stride = 4;
    int stage2_rows = 3, stage2_cols = 3, stage2_horizon = 10, stage2_stride = 1;
    int stage3_rows = 2, stage3_cols = 2, stage3_horizon = 22, stage3_stride = 1;
    double fast_path_dist = 3.8, qhead_anomaly_thr = 0.04;

    void validate() const {
        if (!(0 <= soft_ms && soft_ms <= hard_ms && 0 < hard_ms && hard_ms <= 18.5 &&
              0 <= critic_margin && critic_margin <= 2 && 0 <= prior_c && prior_c <= 1 &&
              0 <= worst_w && worst_w <= 1 && 0 <= qre_w && qre_w <= 1 &&
              0 <= hyst_margin && std::isfinite(hyst_margin) &&
              std::abs(contempt) <= 1 && std::abs(contempt + contempt_late) <= 1 &&
              0 <= fast_path_dist && std::isfinite(fast_path_dist) &&
              0 <= qhead_anomaly_thr && std::isfinite(qhead_anomaly_thr) &&
              2 <= stage3_rows && stage3_rows <= stage2_rows && stage2_rows <= stage1_rows && stage1_rows <= 5 &&
              2 <= stage3_cols && stage3_cols <= stage2_cols && stage2_cols <= stage1_cols && stage1_cols <= 4 &&
              0 < stage1_horizon && stage1_horizon < stage2_horizon && stage2_horizon < stage3_horizon &&
              0 < stage1_stride && 0 < stage2_stride && 0 < stage3_stride))
            throw std::invalid_argument("Invalid M2-H search options");
    }
};

struct M2HDecision {
    int action = IDLE_ACTION, root_action = IDLE_ACTION, completed_stage = 0;
    float root_value = 0, search_value = 0;
    bool fast_path = false, witness = false, witness_reused = false, valid = true;
    double elapsed_ms = 0;

    bool searched() const { return completed_stage != 0; }
    bool overridden() const { return searched() && action != root_action; }
};

struct M2HStats {
    std::array<std::size_t, 3> completed{};
    std::size_t fast_path = 0, witness = 0, witness_reused = 0, overrides = 0, invalid = 0, over_20 = 0;
    std::vector<double> latency;

    void record(const M2HDecision& decision) {
        for (int stage = 0; stage < decision.completed_stage; ++stage) ++completed[stage];
        fast_path += decision.fast_path;
        witness += decision.witness;
        witness_reused += decision.witness_reused;
        overrides += decision.overridden();
        invalid += !decision.valid;
        over_20 += decision.elapsed_ms >= 20.0;
        latency.push_back(decision.elapsed_ms);
    }

    struct Summary {
        double p50, p95, p99, p999, max;
    };

    Summary summarize() const {
        if (latency.empty()) return {};
        auto sorted = latency;
        std::sort(sorted.begin(), sorted.end());
        const auto percentile = [&](double p) { return sorted[std::size_t(std::ceil(p * sorted.size())) - 1]; };
        return {percentile(.5), percentile(.95), percentile(.99), percentile(.999), sorted.back()};
    }
};

namespace g4_m2h {
using Joint = std::array<int, 2>;
using WDL = std::array<double, 3>;
using m2a::Actions;
inline constexpr int actions = G4_NUM_ACTIONS;

struct G4SearchObservations {
    float self[2 * G4_SELF_DIM];
    float bullets[2 * G4_MAX_BULLETS * G4_BULLET_DIM];
    float mask[2 * G4_MAX_BULLETS];

    G4Input input(int p) const {
        return {self + p * G4_SELF_DIM, bullets + p * G4_MAX_BULLETS * G4_BULLET_DIM,
                mask + p * G4_MAX_BULLETS};
    }

    void extract(const PublicFrame& frame, const G4MazeExt& maze,
                 const G4SeatTracker (&trackers)[2], int ticks) {
        extract_g4_both(frame, maze, trackers, ticks, self, bullets, mask);
    }
};

inline int best_action(const float* logits) {
    return int(std::max_element(logits, logits + actions) - logits);
}

inline bool finite(const float* values, int count) {
    return std::all_of(values, values + count, [](float x) { return std::isfinite(x); });
}

inline WDL probabilities(const G4Output& out) {
    WDL p{};
    const float top = *std::max_element(std::begin(out.wdl), std::end(out.wdl));
    double sum = 0;
    for (int k = 0; k < 3; ++k) sum += p[k] = std::exp(double(out.wdl[k]) - top);
    for (auto& x : p) x /= sum;
    return p;
}

inline float value(const WDL (&p)[2], int seat, float contempt) {
    const auto& own = p[seat];
    const auto& opp = p[1 - seat];
    return float(std::clamp(0.5 * (own[0] - own[2] - opp[0] + opp[2] -
                                   contempt * (own[1] + opp[1])), -1.0, 1.0));
}

inline float outcome(int winner, int seat, float contempt) {
    if (winner != 0 && winner != 1) return -contempt;
    return winner == seat ? 1.0f : -1.0f;
}

inline bool close(const PublicFrame& f, double cells = 4.0) {
    const auto& a = f.tanks[0];
    const auto& b = f.tanks[1];
    const double dx = a.x - b.x, dy = a.y - b.y, range = cells * f.scale;
    return dx * dx + dy * dy < range * range;
}

inline bool far_calm(const PublicFrame& frame, const tt::Round& walls, const G4Ballistics& paths, double cells) {
    const auto& a = frame.tanks[0];
    const auto& b = frame.tanks[1];
    const double dx = a.x - b.x, dy = a.y - b.y, range = cells * frame.scale;
    if (dx * dx + dy * dy <= range * range) return false;
    for (int p = 0; p < 2; ++p) {
        for (const auto& aim : paths.aim[p])
            if (aim.hits_target) return false;
        for (const auto& bank : paths.bank_any[p])
            if (bank.angle) return false;
        // Include the distance a tank can travel during the live-flight probe.
        const double radius = 0.35 * frame.scale + 30 * std::max(walls.forward_speed, walls.backup_speed) / 5.0;
        for (int k = 0; k < frame.bullet_count; ++k) {
            const auto& flight = paths.live[k].flight;
            if (detail::can_harm(detail::simulation_bullet(frame.bullets[k]), paths.targets[p], p) &&
                g4_detail::distance_sq(paths.targets[p], frame.bullets[k].x, frame.bullets[k].y) <= radius * radius)
                return false;
            for (int t = 0; t < flight.length; ++t) {
                const auto& sample = flight.samples[t];
                if ((frame.bullets[k].owner != p || sample.has_bounced) &&
                    g4_detail::distance_sq(paths.targets[p], sample.x, sample.y) <= radius * radius)
                    return false;
            }
        }
    }
    return true;
}

inline G4SeatTracker opponent_tracker(const PublicFrame& frame, const G4SeatTracker& own, int seat) {
    // History and shot cadence are public. Delivered actions and trigger state are seat-local.
    auto opp = own;
    static_cast<SeatTracker&>(opp) = m2a::public_tracker(frame, own, 1 - seat);
    opp.own_trigger_released = !own.opp_fired_last_frame;
    opp.own_last_action_known = false;
    opp.own_latch_known = false;
    opp.own_move_streak = 0;
    return opp;
}

struct Node {
    tt::State state;
    V3Referee referee;
    G4SeatTracker trackers[2];
};

struct Cell {
    Node node;
    Joint next;
    std::optional<int> winner;
};

inline SearchDeadline after_ms(SearchDeadline start, double ms) {
    return start + std::chrono::duration_cast<SearchClock::duration>(
        std::chrono::duration<double, std::milli>(ms));
}

struct Deadline {
    SearchDeadline soft = SearchDeadline::max(), hard = SearchDeadline::max();

    bool ready(std::chrono::microseconds reserve = {}) const {
        const auto now = SearchClock::now();
        return now < soft && (hard == SearchDeadline::max() || hard - now > reserve);
    }
};

class ClosedLoop {
public:
    ClosedLoop(const G4MazeExt& maze, const G4Net& policy, const G4Net& value,
               bool fastroll, Deadline deadline = {})
        : maze_(maze), policy_(policy), value_(value), fastroll_(fastroll),
          deadline_(deadline), sim_(&maze.geometry()) {}

    bool valid() const { return valid_; }

    bool advance(Cell& cell, int ticks, int stride, bool final_leaf, int seat, float contempt, float& payoff) {
        if (!deadline_.ready()) return false;
        auto& node = cell.node;
        if (!cell.winner) {
            auto next = cell.next;
            for (int t = 0; t < ticks && !cell.winner; ++t) {
                if ((t % 2 == 0) && !deadline_.ready()) return false;
                if (t != 0 && t % stride == 0 && !policy(node, next)) return false;
                step(cell, next);
                if (node.state.alive_count < 2 && !settle(cell)) return false;
                for (auto& a : next) a &= ~1;
            }
        }
        if (cell.winner) {
            payoff = outcome(*cell.winner, seat, contempt);
            return deadline_.ready();
        }

        if (!deadline_.ready(std::chrono::microseconds(1200))) return false;
        const auto obs = observe(node);
        const G4Input input[2]{obs.input(0), obs.input(1)};
        G4Output out[2];
        if (final_leaf) value_.forward_both_value_only(input, out);
        else {
            // Cache the next stage's first action, but ALWAYS score the leaf with calibrated value_ (ValCal Hydra)!
            policy_.forward_both_full(input, out);
            for (int p = 0; p < 2; ++p) {
                if (!finite(out[p].logits, actions)) return valid_ = false;
                cell.next[p] = best_action(out[p].logits);
            }
            if (fastroll_) value_.forward_both_value_only(input, out);
        }
        const WDL p[2]{probabilities(out[0]), probabilities(out[1])};
        payoff = value(p, seat, contempt);
        valid_ = std::isfinite(payoff);
        return valid_ && deadline_.ready();
    }

private:
    const G4MazeExt& maze_;
    const G4Net& policy_;
    const G4Net& value_;
    bool fastroll_;
    Deadline deadline_;
    tt::Simulator sim_;
    bool valid_ = true;

    PublicFrame frame(const Node& node) const {
        return snapshot(maze_.geometry(), node.state, node.referee.active_cap);
    }

    G4SearchObservations observe(const Node& node) const {
        G4SearchObservations obs;
        obs.extract(frame(node), maze_, node.trackers, node.referee.active_ticks);
        return obs;
    }

    bool policy(const Node& node, Joint& next) {
        if (!deadline_.ready(std::chrono::microseconds(1000))) return false;
        const auto obs = observe(node);
        const G4Input input[2]{obs.input(0), obs.input(1)};
        G4Output out[2];
        if (fastroll_) policy_.forward_both_full(input, out);
        else policy_.forward_both_policy_only(input, out);
        for (int p = 0; p < 2; ++p) {
            if (!finite(out[p].logits, actions)) return valid_ = false;
            next[p] = best_action(out[p].logits);
        }
        return deadline_.ready();
    }

    void step(Cell& cell, const Joint& next) {
        auto& node = cell.node;
        const auto before = frame(node);
        tt::Events events;
        const auto r = node.referee.step(sim_, node.state, action_bits(next[0]), action_bits(next[1]), events);
        if (r.result.done) cell.winner = r.result.winner;
        if (cell.winner || node.state.alive_count < 2) return;
        const auto after = frame(node);
        for (int p = 0; p < 2; ++p) node.trackers[p].observe(before, after, p, next[p]);
    }

    bool settle(Cell& cell) {
        auto& node = cell.node;
        const int seat = node.state.tanks[0].alive ? 0 : 1;
        const double near = 0.65 * maze_.geometry().scale;
        // Resolve actual draws in the grace period. First kill alone does not label a win.
        while (!cell.winner) {
            if (!deadline_.ready()) return false;
            Joint next{IDLE_ACTION, IDLE_ACTION};
            if (node.state.alive_count == 1 && node.state.bullet_count) {
                auto trial = node.state;
                detail::survivor_step(sim_, trial, seat, IDLE_ACTION);
                double best = trial.tanks[seat].alive ? detail::nearest_threat_sq(trial, seat) : -1;
                if (best < near * near) {
                    for (int a = 0; a < actions; a += 2) {
                        if (a == IDLE_ACTION) continue;
                        trial = node.state;
                        detail::survivor_step(sim_, trial, seat, a);
                        if (!trial.tanks[seat].alive) continue;
                        const auto distance = detail::nearest_threat_sq(trial, seat);
                        if (distance > best) {
                            best = distance;
                            next[seat] = a;
                        }
                    }
                }
            }
            tt::Events events;
            const auto r = node.referee.step(sim_, node.state, action_bits(next[0]), action_bits(next[1]), events);
            if (r.result.done) cell.winner = r.result.winner;
        }
        return true;
    }
};

template<class Score>
inline void rank_actions(Actions& list, int count, Score score) {
    std::array<int, actions> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return score(a) == score(b) ? a < b : score(a) > score(b);
    });
    for (int a : order) {
        if (list.size >= count) break;
        list.add(a);
    }
}

inline double row_worst(const PayoffMatrix& matrix, int i) {
    return *std::min_element(matrix.q[i].begin(), matrix.q[i].begin() + matrix.cols);
}

inline void add_qhead(Actions& rows, Actions& cols, const PayoffMatrix& q, int baseline,
                      int row_limit, int col_limit, SearchDeadline stop) {
    // The shifted positive matrix LP provides the support directly.
    NashSolution nash;
    if (!detail::refine_nash(q, nash, stop) || !nash.used_simplex) return;
    Actions support;
    rank_actions(support, 2, [&](int a) { return nash.sigma[a]; });
    for (int i = 0; i < support.size && rows.size < row_limit; ++i)
        rows.add(support.keys[i]);

    Actions lethal;
    rank_actions(lethal, 2, [&](int a) { return -q.q[baseline][a]; });
    for (int i = 0; i < lethal.size && cols.size < col_limit; ++i)
        cols.add(lethal.keys[i]);
}

inline Strategy softmax(Strategy logits, int count) {
    const double max = *std::max_element(logits.begin(), logits.begin() + count);
    double sum = 0;
    for (int i = 0; i < count; ++i) sum += logits[i] = std::exp(logits[i] - max);
    for (int i = 0; i < count; ++i) logits[i] /= sum;
    return logits;
}

struct Solution {
    int selected;
    float value;
    Strategy row_score{}, column_score{};
};

inline std::optional<Solution> solve(const PayoffMatrix& q, const Actions& rows, const Actions& cols,
                                    int baseline, const float* own, const float* opp,
                                    const M2HConfig& cfg, SearchDeadline stop) {
    const int base = rows.index(baseline);
    if (base >= rows.size) return std::nullopt;
    NashSolution nash;
    if (!detail::refine_nash(q, nash, stop) || !nash.used_simplex) return std::nullopt;
    Strategy row_prior{}, col_prior{};
    for (int i = 0; i < q.rows; ++i) row_prior[i] = double(own[rows.keys[i]]) - own[baseline];
    for (int j = 0; j < q.cols; ++j) col_prior[j] = double(opp[cols.keys[j]]) - opp[cols.keys[0]];
    auto sigma = softmax(row_prior, q.rows), tau = softmax(col_prior, q.cols);
    const double temperature = std::max(cfg.prior_c, 0.025);
    for (int iter = 0; iter < 16; ++iter) {
        if (SearchClock::now() >= stop) return std::nullopt;
        Strategy col_logit{}, row_logit{};
        for (int j = 0; j < q.cols; ++j) {
            double u = 0;
            for (int i = 0; i < q.rows; ++i) u -= sigma[i] * q.q[i][j];
            col_logit[j] = (u + cfg.prior_c * col_prior[j]) / temperature;
        }
        const auto next_tau = softmax(col_logit, q.cols);
        for (int j = 0; j < q.cols; ++j) tau[j] = 0.5 * (tau[j] + next_tau[j]);
        for (int i = 0; i < q.rows; ++i) {
            const double u = std::inner_product(q.q[i].begin(), q.q[i].begin() + q.cols, tau.begin(), 0.0);
            row_logit[i] = (u + cfg.prior_c * row_prior[i]) / temperature;
        }
        const auto next_sigma = softmax(row_logit, q.rows);
        for (int i = 0; i < q.rows; ++i) sigma[i] = 0.5 * (sigma[i] + next_sigma[i]);
    }

    Strategy mix_sigma{}, mix_tau{};
    for (int i = 0; i < q.rows; ++i) mix_sigma[i] = std::lerp(nash.sigma[i], sigma[i], cfg.qre_w);
    for (int j = 0; j < q.cols; ++j) mix_tau[j] = std::lerp(nash.tau[j], tau[j], cfg.qre_w);
    Solution result{base, 0};
    double qre_value = 0;
    for (int i = 0; i < q.rows; ++i) {
        const auto ev = std::inner_product(q.q[i].begin(), q.q[i].begin() + q.cols, mix_tau.begin(), 0.0);
        const auto qre_ev = std::inner_product(q.q[i].begin(), q.q[i].begin() + q.cols, tau.begin(), 0.0);
        qre_value += sigma[i] * qre_ev;
        result.row_score[i] = std::lerp(ev, row_worst(q, i), cfg.worst_w) + cfg.prior_c * row_prior[i];
    }
    const int best = int(std::max_element(result.row_score.begin(), result.row_score.begin() + q.rows) -
                         result.row_score.begin());
    if (result.row_score[best] - result.row_score[base] >= cfg.critic_margin) result.selected = best;
    for (int j = 0; j < q.cols; ++j) {
        double ev = 0;
        for (int i = 0; i < q.rows; ++i) ev -= mix_sigma[i] * q.q[i][j];
        const double worst = -std::min(q.q[base][j], q.q[result.selected][j]);
        result.column_score[j] = std::lerp(ev, worst, cfg.worst_w) + cfg.prior_c * col_prior[j];
    }
    result.value = float(std::clamp(qre_value, -1.0, 1.0));
    return result;
}

inline Actions prune(const Actions& old, const Strategy& scores, int count, int anchor = -1,
                     int selected = -1) {
    Actions next;
    if (anchor >= 0) next.add(anchor);
    if (selected >= 0) next.add(selected);
    auto ordered = old.keys;
    std::sort(ordered.begin(), ordered.begin() + old.size, [&](int a, int b) {
        const auto qa = scores[old.index(a)], qb = scores[old.index(b)];
        return qa == qb ? a < b : qa > qb;
    });
    for (int i = 0; i < old.size && next.size < count; ++i) next.add(ordered[i]);
    return next;
}
} // namespace g4_m2h

class M2HSearcher {
public:
    M2HSearcher(const G4Net& root, const G4Net& value, M2HConfig config = {},
                const G4Net* rollout = nullptr, const G4QHead* qhead = nullptr,
                const G4Net* root2 = nullptr, const G4Net* root3 = nullptr)
        : root_(root), value_(value), cfg_(config), rollout_(rollout), qhead_(qhead),
          ensemble_{root2, root3} {
        cfg_.validate();
        if (qhead_ && qhead_->hidden_dim() != root_.hidden_dim())
            throw std::invalid_argument("V4QMAT02 must match the primary root embedding width");
        if (rollout_ && rollout_->hidden_dim() != 256)
            throw std::invalid_argument("V4-FastRoll must have hidden width 256");
    }

    void reset() { settling_.reset(); }

    M2HDecision choose(const PublicFrame& frame, const G4MazeExt& maze,
                       const G4SeatTracker& own, int seat, int active_ticks,
                       g4_m2h::G4SearchObservations* root_observations = nullptr) {
        const auto start = SearchClock::now();
        auto decision = search(frame, maze, own, seat, active_ticks, start, root_observations);
        decision.elapsed_ms = std::chrono::duration<double, std::milli>(SearchClock::now() - start).count();
        return decision;
    }

private:
    const G4Net& root_;
    const G4Net& value_;
    const M2HConfig cfg_;
    const G4Net* rollout_;
    const G4QHead* qhead_;
    const G4Net* ensemble_[2];
    SettlingWitnessV2 settling_;

    M2HDecision search(const PublicFrame& frame, const G4MazeExt& maze, const G4SeatTracker& own,
                       int seat, int ticks, SearchDeadline start, g4_m2h::G4SearchObservations* root_obs) {
        using namespace g4_m2h;
        const Deadline stop{after_ms(start, cfg_.soft_ms), after_ms(start, cfg_.hard_ms)};
        M2HDecision result;
        if (!frame.tanks[seat].alive || ticks >= frame.max_frames || !frame.tanks[1 - seat].alive) {
            int winner = -1;
            if (!frame.tanks[seat].alive) winner = frame.tanks[1 - seat].alive ? 1 - seat : -1;
            else if (!frame.tanks[1 - seat].alive) {
                const auto w = settling_.choose(frame, maze, own, seat, stop.hard);
                result.action = result.root_action = w.action;
                result.witness = w.proved;
                result.witness_reused = w.reused;
                if (w.proved) winner = seat;
            }
            result.root_value = outcome(winner, seat, cfg_.contempt);
            return result;
        }
        settling_.reset();
        Node node{};
        node.referee = {frame.max_frames, ticks};
        node.trackers[seat] = own;
        node.trackers[1 - seat] = opponent_tracker(frame, own, seat);
        for (auto& tracker : node.trackers) tracker.contempt_c = cfg_.contempt;

        G4SearchObservations local;
        auto& obs = root_obs ? *root_obs : local;
        const G4Ballistics paths(frame, maze);
        extract_g4_both(frame, maze, node.trackers, ticks, obs.self, obs.bullets, obs.mask, paths);
        const G4Input input[2]{obs.input(0), obs.input(1)};
        G4Output root[2];
        float h[2][G4Net::max_hidden];
        const bool use_qhead = qhead_ && !cfg_.pure;
        root_.forward_both_full(input, root, use_qhead ? h[0] : nullptr, use_qhead ? h[1] : nullptr);
        WDL p[2]{probabilities(root[0]), probabilities(root[1])};
        int models = 1;
        for (const auto* net : ensemble_) {
            if (!net || stop.hard - SearchClock::now() <= std::chrono::microseconds(1500)) continue;
            G4Output add[2];
            net->forward_both_full(input, add);
            for (int s = 0; s < 2; ++s) {
                const auto more = probabilities(add[s]);
                for (int k = 0; k < 3; ++k) p[s][k] += more[k];
                for (int a = 0; a < actions; ++a) root[s].logits[a] += add[s].logits[a];
            }
            ++models;
        }
        for (int s = 0; s < 2; ++s) {
            for (auto& prob : p[s]) prob /= models;
            for (auto& logit : root[s].logits) logit /= models;
            result.valid &= finite(root[s].logits, actions);
        }
        const float contempt = cfg_.contempt + (ticks > 500 && p[seat][1] > 0.65 ? cfg_.contempt_late : 0);
        result.root_value = value(p, seat, contempt);
        result.valid &= std::isfinite(result.root_value);
        if (!result.valid) {
            result.root_value = 0;
            return result;
        }

        const auto* own_logits = root[seat].logits;
        const auto* opp_logits = root[1 - seat].logits;
        int baseline = best_action(own_logits);
        const int prev = own.own_last_action & ~1;
        if (cfg_.hysteresis && !(baseline & 1) && own.own_last_action_known && prev >= 0 && prev < actions &&
            input[seat].self[194 + prev / 2] >= 0.999f && input[seat].self[211 + prev / 2] >= 0.999f &&
            double(own_logits[baseline]) - own_logits[prev] <= cfg_.hyst_margin)
            baseline = prev;
        result.action = result.root_action = baseline;
        if (cfg_.pure || !stop.ready()) return result;

        PayoffMatrix qhead_matrix{actions, actions};
        double anomaly = 0;
        if (use_qhead) {
            float q[actions][actions];
            // Q-head training uses the primary model's latent space.
            qhead_->evaluate(h[0], h[1], q);
            for (int i = 0; i < actions; ++i) {
                if (!finite(q[i], actions)) {
                    result.valid = false;
                    return result;
                }
                for (int j = 0; j < actions; ++j)
                    qhead_matrix.q[i][j] = seat == 0 ? q[i][j] : -q[j][i];
            }
            const double baseline_worst = row_worst(qhead_matrix, baseline);
            for (int i = 0; i < actions; ++i)
                anomaly = std::max(anomaly, row_worst(qhead_matrix, i) - baseline_worst);
        }
        if (far_calm(frame, maze.geometry(), paths, cfg_.fast_path_dist) &&
            (!use_qhead || anomaly < cfg_.qhead_anomaly_thr)) {
            result.fast_path = true;
            return result;
        }

        Actions rows, cols;
        rows.add(baseline);
        cols.add(best_action(opp_logits));
        if (use_qhead)
            add_qhead(rows, cols, qhead_matrix, baseline, cfg_.stage1_rows, cfg_.stage1_cols,
                      std::min(stop.soft, SearchClock::now() + std::chrono::microseconds(250)));
        rank_actions(rows, cfg_.stage1_rows, [&](int a) { return own_logits[a]; });
        rank_actions(cols, cfg_.stage1_cols, [&](int a) { return opp_logits[a]; });

        node.state = public_hypothesis(frame, maze, own, seat);
        node.state.tanks[1 - seat].trigger_released = node.trackers[1 - seat].own_trigger_released;
        const auto& policy = rollout_ ? *rollout_ : value_;
        ClosedLoop loop(maze, policy, value_, rollout_ != nullptr, stop);
        Cell cells[5][4];
        auto stage_rows = rows, stage_cols = cols;
        const int horizons[]{0, cfg_.stage1_horizon, cfg_.stage2_horizon, cfg_.stage3_horizon};
        const int strides[]{cfg_.stage1_stride, cfg_.stage2_stride, cfg_.stage3_stride};
        const int next_rows[]{cfg_.stage2_rows, cfg_.stage3_rows};
        const int next_cols[]{cfg_.stage2_cols, cfg_.stage3_cols};
        for (int stage = 0; stage < 3; ++stage) {
            PayoffMatrix matrix{stage_rows.size, stage_cols.size};
            for (int i = 0; i < stage_rows.size; ++i) {
                for (int j = 0; j < stage_cols.size; ++j) {
                    if (!stop.ready()) return result;
                    auto& cell = cells[rows.index(stage_rows.keys[i])][cols.index(stage_cols.keys[j])];
                    if (stage == 0) {
                        cell = {node, {}, std::nullopt};
                        cell.next[seat] = rows.keys[i];
                        cell.next[1 - seat] = cols.keys[j];
                    }
                    if (!loop.advance(cell, horizons[stage + 1] - horizons[stage], strides[stage],
                                      stage == 2, seat, contempt, matrix.q[i][j])) {
                        result.valid = loop.valid();
                        return result;
                    }
                }
            }
            const auto solved = solve(matrix, stage_rows, stage_cols, baseline, own_logits, opp_logits,
                                      cfg_, std::min(stop.soft, stop.hard));
            if (!solved || !stop.ready()) break;
            result.completed_stage = stage + 1;
            result.search_value = solved->value;
            result.action = stage_rows.keys[solved->selected];
            if (stage == 2) break;
            stage_rows = prune(stage_rows, solved->row_score, next_rows[stage], baseline, result.action);
            stage_cols = prune(stage_cols, solved->column_score, next_cols[stage]);
        }
        return result;
    }
};
} // namespace v4
