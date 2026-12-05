#pragma once

#include "features.hpp"
#include "nash_solver.hpp"

namespace v4 {
inline int remaining_settling(const PublicFrame& frame, const SeatTracker& tracker) {
    constexpr int duration = detail::SETTLING_FRAMES;
    if (tracker.first_death_frame < 0 ||
        std::uint64_t(tracker.first_death_frame) > frame.frame ||
        std::uint64_t(tracker.first_death_frame) < frame.round_start_frame)
        return duration;
    const auto age = frame.frame - std::uint64_t(tracker.first_death_frame);
    return duration - int(std::min<std::uint64_t>(duration, age));
}

inline tt::State public_hypothesis(const PublicFrame& frame, const MazeCache& maze,
                                  const SeatTracker& tracker, int seat) {
    tt::State result{};
    result.round_key = maze.geometry().key;
    result.frame = frame.frame;
    result.round_start_frame = frame.round_start_frame;
    result.reset_count = -1;
    result.rng = {0};
    for (int p = 0; p < 2; ++p) {
        const auto& t = frame.tanks[p];
        result.tanks[p] = {t.x, t.y, t.rotation, 0, t.bullets_fired, t.alive,
                           p != seat || tracker.own_trigger_released, false, false, false};
        result.alive_count += t.alive;
    }
    result.end_count = -1;
    if (result.alive_count < 2) {
        // A second death restarts the clock. Its countdown is immaterial to the draw.
        const int remaining = result.alive_count == 1
            ? remaining_settling(frame, tracker) : detail::SETTLING_FRAMES;
        result.end_count = 50 + remaining;
        result.frozen = remaining == 0;
    }
    result.bullet_count = static_cast<std::uint8_t>(frame.bullet_count);
    for (int i = 0; i < frame.bullet_count; ++i) {
        result.bullets[i] = detail::simulation_bullet(frame.bullets[i]);
        result.bullet_depth = std::max(result.bullet_depth, result.bullets[i].id);
    }
    return result;
}

namespace detail {
inline void exact_step(tt::Simulator& sim, tt::State& state, int a0, int a1) {
    tt::Events events;
    tt::set_inputs(state, action_bits(a0), action_bits(a1));
    sim.step<tt::Mode::exact>(state, events);
}

inline void survivor_step(tt::Simulator& sim, tt::State& state, int seat, int move) {
    exact_step(sim, state, seat == 0 ? move : IDLE_ACTION, seat == 1 ? move : IDLE_ACTION);
}

inline double nearest_threat_sq(const tt::State& state, int seat) {
    const auto& tank = state.tanks[seat];
    double clearance = NO_WALL;
    for (const auto& b : tt::active_bullets(state)) {
        if (!can_harm(b, tank, seat)) continue;
        const double dx = b.x - tank.x, dy = b.y - tank.y;
        clearance = std::min(clearance, dx * dx + dy * dy);
    }
    return clearance;
}
} // namespace detail

struct Witness {
    struct Fingerprint {
        VisiblePose tank{};
        std::array<tt::Bullet, MAX_BULLETS> bullets{};
        int count = 0;

        bool matches(const PublicFrame& frame, int seat) const {
            const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
            const auto& actual = frame.tanks[seat];
            if (count != frame.bullet_count || !near(tank.x, actual.x) ||
                !near(tank.y, actual.y) || !near(tank.rotation, actual.rotation)) return false;
            for (int i = 0; i < count; ++i) {
                const auto& a = frame.bullets[i];
                const auto& b = bullets[i];
                if (a.id != b.id || a.owner != b.owner || a.lifetime != b.lifetime ||
                    a.has_bounced != b.has_bounced || !near(a.x, b.x) || !near(a.y, b.y) ||
                    !near(a.x_speed, b.x_speed) || !near(a.y_speed, b.y_speed)) return false;
            }
            return true;
        }
    };

    std::array<std::uint8_t, detail::SETTLING_FRAMES> actions{};
    std::array<Fingerprint, detail::SETTLING_FRAMES> expected{};
    std::uint64_t first_frame = 0, round_start = 0;
    int length = 0, next = 0, seat = -1;
};

class SettlingWitness {
    static constexpr int width = 14;
    struct Node {
        tt::State state{};
        std::array<std::uint8_t, detail::SETTLING_FRAMES> actions{};
        double clearance = NO_WALL;
    };
    Witness witness_;

    void save(const Node& node, int length, const tt::State& initial,
              tt::Simulator& sim, int seat) {
        witness_.first_frame = initial.frame;
        witness_.round_start = initial.round_start_frame;
        witness_.seat = seat;
        witness_.actions = node.actions;
        witness_.length = length;
        witness_.next = 1;
        auto replay = initial;
        for (int i = 0; i < length; ++i) {
            auto& expected = witness_.expected[i];
            const auto& tank = replay.tanks[seat];
            expected.tank = {tank.x, tank.y, tank.rotation};
            expected.count = replay.bullet_count;
            std::copy_n(replay.bullets, replay.bullet_count, expected.bullets.begin());
            detail::survivor_step(sim, replay, seat, node.actions[i]);
        }
    }

public:
    struct Decision {
        int action = IDLE_ACTION;
        int survival_frames = 0;
        bool proved = false, reused = false;
    };

    const Witness& witness() const { return witness_; }
    void reset() { witness_.length = 0; }

    Decision choose(const PublicFrame& frame, const MazeCache& maze, const SeatTracker& tracker,
                    int seat, SearchDeadline deadline) {
        if (!frame.tanks[seat].alive || frame.tanks[1 - seat].alive) {
            reset();
            return {};
        }
        if (witness_.next < witness_.length && witness_.seat == seat &&
            witness_.round_start == frame.round_start_frame &&
            frame.frame == witness_.first_frame + witness_.next &&
            witness_.expected[witness_.next].matches(frame, seat)) {
            const int remaining = witness_.length - witness_.next;
            return {witness_.actions[witness_.next++], remaining, true, true};
        }
        reset();
        const int horizon = remaining_settling(frame, tracker);
        if (horizon == 0) return {IDLE_ACTION, 0, true, false};
        if (SearchClock::now() >= deadline) return {};

        tt::Simulator sim;
        sim.bind(&maze.geometry());
        const auto initial = public_hypothesis(frame, maze, tracker, seat);
        std::array<Node, width> beam;
        std::array<Node, width * DODGE_MOVES> candidates;
        std::array<int, width * DODGE_MOVES> indices;
        beam[0].state = initial;
        int size = 1;
        Decision best;
        double best_clearance = -NO_WALL;

        for (int depth = 0; depth < horizon && size > 0; depth += 2) {
            int count = 0;
            for (int root = 0; root < size; ++root) {
                const auto& parent = beam[root];
                const bool empty = parent.state.bullet_count == 0;
                for (int m = 0; m < (empty ? 1 : DODGE_MOVES); ++m) {
                    if (SearchClock::now() >= deadline) return best;
                    const int move = empty ? IDLE_ACTION : 2 * m;
                    auto& child = candidates[count];
                    child = parent;
                    child.clearance = NO_WALL;
                    const int stop = std::min(depth + (empty ? horizon : 2), horizon);
                    for (int t = depth; t < stop; ++t) {
                        if (empty && SearchClock::now() >= deadline) return best;
                        child.actions[t] = static_cast<std::uint8_t>(move);
                        detail::survivor_step(sim, child.state, seat, move);
                        if (!child.state.tanks[seat].alive) break;
                        child.clearance = std::min(child.clearance, detail::nearest_threat_sq(child.state, seat));
                        if (t + 1 > best.survival_frames ||
                            (t + 1 == best.survival_frames && child.clearance > best_clearance)) {
                            best = {child.actions[0], t + 1, false, false};
                            best_clearance = child.clearance;
                        }
                        if (tt::phase(child.state) == tt::Phase::frozen || t + 1 == horizon) {
                            save(child, t + 1, initial, sim, seat);
                            return {child.actions[0], t + 1, true, false};
                        }
                    }
                    if (child.state.tanks[seat].alive) {
                        indices[count] = count;
                        ++count;
                    }
                }
            }

            std::sort(indices.begin(), indices.begin() + count, [&](int a, int b) {
                if (candidates[a].clearance != candidates[b].clearance)
                    return candidates[a].clearance > candidates[b].clearance;
                return a < b;
            });
            size = 0;
            for (int i = 0; i < count && size < width; ++i) {
                const auto& child = candidates[indices[i]];
                const auto& tank = child.state.tanks[seat];
                // With no firing and no deaths, equal poses share the same ordered bullets.
                const auto same_pose = [&](const Node& other) {
                    const auto& t = other.state.tanks[seat];
                    return t.x == tank.x && t.y == tank.y && t.rotation == tank.rotation &&
                           t.pose_clear == tank.pose_clear;
                };
                if (std::none_of(beam.begin(), beam.begin() + size, same_pose)) beam[size++] = child;
            }
        }
        return best;
    }
};
} // namespace v4
