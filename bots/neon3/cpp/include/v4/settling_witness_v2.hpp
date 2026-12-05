#pragma once

#include "settling_witness.hpp"

#include <cstring>
#include <tuple>

namespace v4 {
class SettlingWitnessV2 {
    static constexpr int width = 20;
    static constexpr int fine_frames = 20;
    static constexpr int horizon_limit = detail::SETTLING_FRAMES;
    static constexpr int lookahead = 12;
    using PoseKey = std::tuple<int, int, int, int>;

    struct Node {
        tt::State state;
        std::array<std::uint8_t, horizon_limit> actions;
    };

    struct Candidate {
        Node node;
        PoseKey pose;
        double distance, wall;
    };

    // A surviving no-fire branch has no bullet removals except expiration.
    // These wall-only samples rank poses; the simulator still verifies each step.
    struct Threats {
        std::array<std::array<tt::Point, MAX_BULLETS>, horizon_limit> samples;
        std::array<int, horizon_limit> counts{};
        int horizon;

        Threats(const tt::Round& walls, const tt::State& state, int seat, int frames)
            : horizon(frames) {
            for (auto bullet : tt::active_bullets(state)) {
                const int last = std::min<int>(horizon - 1, bullet.lifetime);
                for (int t = 0; t <= last; ++t) {
                    if (t) {
                        tt::Events events;
                        events.size = 0;
                        tt::detail::fly<tt::Mode::exact>(walls, bullet, events);
                    }
                    if (bullet.owner != seat || bullet.has_bounced)
                        samples[t][counts[t]++] = {bullet.x, bullet.y};
                }
            }
        }

        double clearance(const tt::Tank& tank, int age) const {
            double distance = NO_WALL;
            for (int t = age; t < std::min(age + lookahead, horizon); ++t) {
                for (int k = 0; k < counts[t]; ++k) {
                    const double dx = samples[t][k].x - tank.x;
                    const double dy = samples[t][k].y - tank.y;
                    distance = std::min(distance, dx * dx + dy * dy);
                }
            }
            return distance;
        }
    };

    Witness witness_;
    std::uint8_t cells_[tt::Round::max_cells]{};
    int w_ = 0, h_ = 0;
    double scale_ = 0, half_ = 0, display_scale_ = 0;

    static double wall_clearance(const tt::Round& walls, const tt::Tank& tank) {
        const double limit = 0.32 * walls.scale;
        double distance = limit * limit;
        const auto& nearby = walls.nearby(tank.x, tank.y);
        for (int i = 0; i < nearby.size; ++i) {
            const auto& wall = walls.rects[nearby.ids[i]];
            const double dx = tank.x - std::clamp(tank.x, wall.x0, wall.x1);
            const double dy = tank.y - std::clamp(tank.y, wall.y0, wall.y1);
            distance = std::min(distance, dx * dx + dy * dy);
        }
        return distance;
    }

    bool save(const PublicFrame& frame, const Node& node, int length, tt::State initial,
              tt::Simulator& sim, int seat, SearchDeadline stop) {
        for (int i = 0; i < length; ++i) {
            if (SearchClock::now() >= stop) return false;
            auto& expected = witness_.expected[i];
            const auto& tank = initial.tanks[seat];
            expected.tank = {tank.x, tank.y, tank.rotation};
            expected.count = initial.bullet_count;
            std::copy_n(initial.bullets, initial.bullet_count, expected.bullets.begin());
            detail::survivor_step(sim, initial, seat, node.actions[i]);
            if (!initial.tanks[seat].alive) return false;
        }
        if (tt::phase(initial) != tt::Phase::frozen || SearchClock::now() >= stop) return false;
        witness_.first_frame = frame.frame;
        witness_.round_start = frame.round_start_frame;
        witness_.seat = seat;
        witness_.actions = node.actions;
        witness_.length = length;
        witness_.next = 1;
        w_ = frame.w;
        h_ = frame.h;
        scale_ = frame.scale;
        half_ = frame.half;
        display_scale_ = frame.display_scale;
        std::copy_n(frame.cells, w_ * h_, cells_);
        return true;
    }

public:
    using Decision = SettlingWitness::Decision;

    const Witness& witness() const { return witness_; }
    void reset() { witness_.length = 0; }

    Decision choose(const PublicFrame& frame, const MazeCache& maze, const SeatTracker& tracker,
                    int seat, SearchDeadline stop) {
        if (!frame.tanks[seat].alive || frame.tanks[1 - seat].alive) {
            reset();
            return {};
        }
        const int remaining = remaining_settling(frame, tracker);
        if (witness_.next < witness_.length && witness_.seat == seat &&
            witness_.round_start == frame.round_start_frame &&
            frame.frame == witness_.first_frame + witness_.next &&
            (tracker.first_death_frame < 0 || remaining <= witness_.length - witness_.next) &&
            frame.w == w_ && frame.h == h_ && frame.scale == scale_ &&
            frame.half == half_ && frame.display_scale == display_scale_ &&
            std::memcmp(frame.cells, cells_, w_ * h_) == 0 &&
            witness_.expected[witness_.next].matches(frame, seat)) {
            const int length = witness_.length - witness_.next;
            return {witness_.actions[witness_.next++], length, true, true};
        }
        reset();
        if (!remaining) return {IDLE_ACTION, 0, true, false};
        stop = std::min(stop, SearchClock::now() + std::chrono::microseconds(9500));
        if (SearchClock::now() >= stop) return {};

        const auto& walls = maze.geometry();
        tt::Simulator sim(&walls);
        const auto initial = public_hypothesis(frame, maze, tracker, seat);

        // An exact idle replay often certifies the whole route before a beam is needed.
        const auto finish_idle = [&](Node node, int depth) -> Decision {
            for (int t = depth; t < remaining; ++t) {
                if (SearchClock::now() >= stop) return {};
                node.actions[t] = IDLE_ACTION;
                detail::survivor_step(sim, node.state, seat, IDLE_ACTION);
                if (!node.state.tanks[seat].alive) return {};
                if (tt::phase(node.state) == tt::Phase::frozen &&
                    save(frame, node, t + 1, initial, sim, seat, stop))
                    return {node.actions[0], t + 1, true, false};
            }
            return {};
        };
        if (const auto idle = finish_idle(Node{initial, {}}, 0); idle.proved) return idle;
        if (SearchClock::now() >= stop) return {};

        const Threats threats(walls, initial, seat, remaining);
        std::array<Node, width> beam;
        std::array<Candidate, width * DODGE_MOVES> candidates;
        std::array<int, width * DODGE_MOVES> order;
        std::array<PoseKey, width> retained;
        beam[0] = {initial, {}};
        int size = 1;
        Decision best;
        double best_distance = -1.0, best_wall = -1.0;
        for (int depth = 0; depth < remaining && size; ) {
            const int end = std::min(remaining, depth + (depth < fine_frames ? 1 : 2));
            int count = 0;
            for (int i = 0; i < size; ++i) {
                for (int move = 0; move < NUM_ACTIONS; move += 2) {
                    if (SearchClock::now() >= stop) return best;
                    auto& child = candidates[count];
                    child.node = beam[i];
                    int age = depth;
                    for (; age < end; ++age) {
                        child.node.actions[age] = static_cast<std::uint8_t>(move);
                        detail::survivor_step(sim, child.node.state, seat, move);
                        if (!child.node.state.tanks[seat].alive) break;
                        if (tt::phase(child.node.state) == tt::Phase::frozen) {
                            if (save(frame, child.node, age + 1, initial, sim, seat, stop))
                                return {child.node.actions[0], age + 1, true, false};
                            return best;
                        }
                    }
                    if (age == depth) continue;
                    const auto& tank = child.node.state.tanks[seat];
                    if (age != end) {
                        if (age > best.survival_frames) {
                            best = {child.node.actions[0], age, false, false};
                            best_distance = best_wall = -1.0;
                        }
                        continue;
                    }
                    child.distance = threats.clearance(tank, age);
                    child.wall = wall_clearance(walls, tank);
                    if (age > best.survival_frames ||
                        (age == best.survival_frames &&
                         std::tie(child.distance, child.wall) > std::tie(best_distance, best_wall))) {
                        best = {child.node.actions[0], age, false, false};
                        best_distance = child.distance;
                        best_wall = child.wall;
                    }
                    const int rotation = (int(std::lround(tank.rotation / 10.0)) + 36) % 36;
                    child.pose = {maze.cell(tank.x, tank.y), rotation,
                                  std::lround(tank.x / 4.0), std::lround(tank.y / 4.0)};
                    order[count] = count;
                    ++count;
                }
            }
            std::sort(order.begin(), order.begin() + count, [&](int a, int b) {
                const auto& lhs = candidates[a];
                const auto& rhs = candidates[b];
                if (lhs.distance != rhs.distance) return lhs.distance > rhs.distance;
                if (lhs.wall != rhs.wall) return lhs.wall > rhs.wall;
                return a < b;
            });
            size = 0;
            for (int i = 0; i < count && size < width; ++i) {
                const auto& child = candidates[order[i]];
                if (std::find(retained.begin(), retained.begin() + size, child.pose) !=
                    retained.begin() + size) continue;
                retained[size] = child.pose;
                beam[size++] = child.node;
            }
            depth = end;
            if (size && (depth % 4 == 0 || !beam[0].state.bullet_count)) {
                if (const auto idle = finish_idle(beam[0], depth); idle.proved) return idle;
            }
        }
        return best;
    }
};
} // namespace v4
