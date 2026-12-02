#pragma once

#include "features.hpp"
#include "v3_schema.hpp"

namespace v4 {
static_assert(V3_MAX_BULLETS == MAX_BULLETS && V3_BULLET_DIM == BULLET_DIM);
static_assert(V3_NUM_ACTIONS == NUM_ACTIONS && SELF_DIM == 100);

struct V3SeatTracker : SeatTracker {
    struct Snapshot {
        VisiblePose poses[2]{};
        std::uint64_t frame = 0;
    };
    static constexpr std::size_t history_size = 16;
    std::array<Snapshot, history_size> history{};
    std::size_t history_count = 0;
    std::uint64_t history_frame = 0;
    std::uint64_t frames_since_shot[2]{30, 30};
    bool own_last_action_known = false;
    bool own_latch_known = true;
    float contempt_c = 0.0f;

    void remember(const PublicFrame& frame) {
        auto& entry = history[frame.frame % history_size];
        for (int p = 0; p < 2; ++p) {
            const auto& t = frame.tanks[p];
            entry.poses[p] = {t.x, t.y, t.rotation};
        }
        entry.frame = frame.frame;
        history_frame = frame.frame;
        history_count = std::min(history_count + 1, history_size);
    }

    void reset(const PublicFrame& frame, float contempt = 0.0f, bool player = true) {
        *this = V3SeatTracker{};
        own_latch_known = player;
        own_trigger_released = player;
        contempt_c = contempt;
        remember(frame);
    }

    const Snapshot* ago(const PublicFrame& frame, unsigned k) const {
        if (history_frame != frame.frame || k >= history_count || k > frame.frame)
            return nullptr;
        const auto& entry = history[(frame.frame - k) % history_size];
        return entry.frame == frame.frame - k ? &entry : nullptr;
    }

    // A negative delivered action is used when observing a public-only stream.
    void observe(const PublicFrame& before, const PublicFrame& after, int seat, int delivered_action) {
        const bool new_round = before.round_start_frame != after.round_start_frame;
        const bool delivered = delivered_action >= 0 && delivered_action < V3_NUM_ACTIONS;
        if (new_round || after.frame != before.frame + 1) {
            reset(after, contempt_c, new_round && delivered);
            return;
        }
        if (!history_count || history_frame != before.frame) {
            reset(before, contempt_c, false);
        }

        const bool previous_latch = own_trigger_released;
        SeatTracker::observe(before, after, seat, delivered ? delivered_action : IDLE_ACTION);
        own_last_action_known = delivered;

        const auto last_id = before.bullet_count ? before.bullets[before.bullet_count - 1].id : 0;
        bool fired[2]{};
        for (int i = after.bullet_count - 1; i >= 0 && after.bullets[i].id > last_id; --i)
            fired[after.bullets[i].owner] = true;
        for (int p = 0; p < 2; ++p)
            frames_since_shot[p] = fired[p] ? 0 : frames_since_shot[p] + 1;

        if (!delivered) {
            own_latch_known = false;
            own_trigger_released = false;
        } else if (fired[seat]) {
            own_latch_known = true;
            own_trigger_released = false;
        } else if (before.tanks[seat].alive && !(delivered_action & 1)) {
            own_latch_known = true;
            own_trigger_released = true;
        } else {
            own_trigger_released = previous_latch;
        }
        remember(after);
    }
};

namespace v3_detail {
inline constexpr int probe_ticks = 24;
inline constexpr int threat_ticks = 18;
inline constexpr int offsets[] = {-30, -20, -10, 0, 10, 20, 30};
inline constexpr int straight = 3;

struct Flight {
    detail::FlightSample samples[probe_ticks];
    int length = 0;
};

inline void trace(const tt::Round& walls, tt::Bullet bullet, Flight& out, int ticks) {
    out.length = std::min<int>(ticks, bullet.lifetime);
    tt::Events events;
    for (int t = 0; t < out.length; ++t) {
        events.size = 0;
        tt::detail::fly<tt::Mode::exact>(walls, bullet, events);
        out.samples[t] = {bullet.x, bullet.y, bullet.has_bounced};
    }
}

inline void shot_flight(const tt::Round& walls, const tt::Tank& shooter, int seat,
                        int offset, Flight& out, int ticks) {
    const auto dir = tt::detail::motion(tt::detail::norm(shooter.rotation + offset));
    const double x = shooter.x + dir.x * walls.scale * 4.5 / 16.0;
    const double y = shooter.y + dir.y * walls.scale * 4.5 / 16.0;
    if (walls.hit(x, y)) return;
    const auto speed = [scale = walls.scale](double component) {
        return component * 4.5 / 7.0 * (scale / 50.0);
    };
    trace(walls, {x, y, speed(dir.x), speed(dir.y), 0, 250, std::uint8_t(seat), false}, out, ticks);
}

inline bool hits(const tt::Round& walls, const tt::Tank& target, const detail::FlightSample& s) {
    return tt::detail::in_shape(walls, target, s.x, s.y);
}

struct Ballistics {
    detail::Ballistics prefix;
    Flight shots[2][std::size(offsets)];
    Flight live[V3_MAX_BULLETS];
    bool close;

    Ballistics(const PublicFrame& frame, const tt::Round& walls,
               const V3SeatTracker& tracker, int seat, const V3SeatTracker* other = nullptr)
        : prefix(frame, walls, other ? -1 : seat),
          close(std::hypot(frame.tanks[0].x - frame.tanks[1].x,
                           frame.tanks[0].y - frame.tanks[1].y) / frame.scale < 3.0) {
        if (!close) return;
        for (int p = 0; p < 2; ++p) {
            const auto& shooter = frame.tanks[p];
            if (!shooter.alive) continue;
            const bool opponent_live = frame.tanks[1 - p].alive;
            const auto* owner = p == seat ? &tracker : other;
            if (!owner && !opponent_live) continue;
            for (std::size_t i = 0; i < std::size(offsets); ++i) {
                if (i == straight) {
                    if (shooter.bullets_fired >= 5) continue;
                    const bool self_trap = owner && owner->own_trigger_released;
                    if (!opponent_live && !self_trap) continue;
                    shot_flight(walls, prefix.targets[p], p, 0, shots[p][i],
                                self_trap ? probe_ticks : threat_ticks);
                } else {
                    shot_flight(walls, prefix.targets[p], p, offsets[i], shots[p][i], probe_ticks);
                }
            }
        }
        if (frame.tanks[0].alive || frame.tanks[1].alive)
            for (int b = 0; b < frame.bullet_count; ++b)
                trace(walls, detail::simulation_bullet(frame.bullets[b]), live[b], probe_ticks);
    }
};

inline float wall_clearance(const tt::Round& walls, tt::Point q) {
    const double radius = 0.25 * walls.scale;
    const double edge = std::min({q.x, q.y, walls.w * walls.scale - q.x, walls.h * walls.scale - q.y});
    if (edge <= 0.0) return 0.0f;
    double best = std::min(radius, edge);
    // MazeCache indexes each rectangle with a margin of 0.32 * scale + 1.
    const auto& nearby = walls.nearby(q.x, q.y);
    for (int j = 0; j < nearby.size; ++j) {
        const auto& rect = walls.rects[nearby.ids[j]];
        const double dx = std::max({rect.x0 - q.x, 0.0, q.x - rect.x1});
        const double dy = std::max({rect.y0 - q.y, 0.0, q.y - rect.y1});
        if (dx < best && dy < best)
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
    }
    return float(best / radius);
}

inline tt::Point grid_point(tt::Point here, const Ego& ego, double scale, int i, int j) {
    const auto delta = ego.direction({double(i), double(j)});
    return {here.x + (0.5 * scale) * delta.x, here.y + (0.5 * scale) * delta.y};
}

inline void aim_probes(const tt::Round& walls, const Ballistics& paths,
                       int seat, float* own_out, float* opp_out) {
    const auto& own = paths.prefix.targets[seat];
    const auto& opp = paths.prefix.targets[1 - seat];
    for (std::size_t i = 0; i < std::size(offsets); ++i) {
        if (i == straight) continue;
        int first_opp = 0, first_own = 0;
        bool self_hit = false;
        if (paths.close && own.alive) {
            const auto& own_flight = paths.shots[seat][i];
            for (int t = 0; t < own_flight.length; ++t) {
                const auto& sample = own_flight.samples[t];
                if (!first_opp && opp.alive && hits(walls, opp, sample)) first_opp = t + 1;
                if (!self_hit && sample.has_bounced && hits(walls, own, sample)) self_hit = true;
            }
            const auto& opp_flight = paths.shots[1 - seat][i];
            for (int t = 0; t < opp_flight.length && !first_own; ++t)
                if (hits(walls, own, opp_flight.samples[t])) first_own = t + 1;
        }
        *own_out++ = float(first_opp != 0);
        *own_out++ = first_opp ? float(first_opp) / 25.0f : 1.0f;
        *own_out++ = float(self_hit);
        *opp_out++ = float(first_own != 0);
        *opp_out++ = first_own ? float(first_own) / 25.0f : 1.0f;
    }
}

inline void move_probes(const PublicFrame& frame, const tt::Round& walls,
                        const Ballistics& paths, const V3SeatTracker& tracker,
                        int seat, float* dodge, float* trap) {
    std::fill_n(dodge, DODGE_MOVES, 1.0f);
    std::fill_n(trap, DODGE_MOVES, 1.0f);
    auto own = paths.prefix.targets[seat];
    if (!paths.close || !own.alive) return;

    const auto& threats = paths.shots[1 - seat];
    const int dodge_until = frame.tanks[1 - seat].alive && frame.tanks[1 - seat].bullets_fired < 5
        ? threat_ticks : 0;
    const auto& fresh = paths.shots[seat][straight];
    const bool can_fire = tracker.own_trigger_released && frame.tanks[seat].bullets_fired < 5;
    struct Hazard {
        const Flight* flight;
        bool needs_bounce;
    };
    Hazard hazards[V3_MAX_BULLETS + 1];
    int hazard_count = 0;
    int trap_until = 0;
    const auto add_hazard = [&](const Flight& flight, bool needs_bounce) {
        if (!flight.length) return;
        if (needs_bounce && !flight.samples[flight.length - 1].has_bounced) return;
        hazards[hazard_count++] = {&flight, needs_bounce};
        trap_until = std::max(trap_until, flight.length);
    };
    if (can_fire) add_hazard(fresh, true);
    for (int b = 0; b < frame.bullet_count; ++b)
        add_hazard(paths.live[b], frame.bullets[b].owner == seat);

    if (!dodge_until && !trap_until) return;
    own.pose_clear = !tt::detail::touches(walls, own);
    for (int m = 0; m < DODGE_MOVES; ++m) {
        auto tank = own;
        tank.input = action_bits(m * 2);
        int dodge_end = dodge_until, trap_end = trap_until;
        for (int t = 1; t <= std::max(dodge_end, trap_end); ++t) {
            tt::detail::move_tank<tt::Mode::exact>(walls, tank);
            if (t <= dodge_end) {
                for (std::size_t i = 0; i < std::size(offsets); ++i) {
                    const int u = t - std::abs(offsets[i]) / 10;
                    if (u >= 1 && u <= threats[i].length && hits(walls, tank, threats[i].samples[u - 1])) {
                        dodge[m] = float(t - 1) / threat_ticks;
                        dodge_end = 0;
                        break;
                    }
                }
            }
            if (t <= trap_end) {
                for (int b = 0; b < hazard_count; ++b) {
                    const auto& hazard = hazards[b];
                    if (t > hazard.flight->length) continue;
                    const auto& sample = hazard.flight->samples[t - 1];
                    if ((!hazard.needs_bounce || sample.has_bounced) && hits(walls, tank, sample)) {
                        trap[m] = float(t - 1) / probe_ticks;
                        trap_end = 0;
                        break;
                    }
                }
            }
        }
    }
}

inline void ammo(const PublicFrame& frame, const V3SeatTracker& tracker, int seat, float* out) {
    int life[2]{250, 250}, bounced[2]{};
    for (int i = 0; i < frame.bullet_count; ++i) {
        const auto& b = frame.bullets[i];
        life[b.owner] = std::min<int>(life[b.owner], b.lifetime);
        bounced[b.owner] += b.has_bounced;
    }
    for (int p : {seat, 1 - seat}) {
        *out++ = frame.tanks[p].bullets_fired >= 5 ? life[p] / 250.0f : 0.0f;
        *out++ = bounced[p] / 5.0f;
        *out++ = std::min<std::uint64_t>(tracker.frames_since_shot[p], 30) / 30.0f;
    }
}

inline void history(const PublicFrame& frame, const V3SeatTracker& tracker, int seat,
                    const Ego& ego, double speed, float* out) {
    std::fill_n(out, 16, 0.0f);
    float* const own_lateral = out + 15;
    const auto& own = frame.tanks[seat];
    const auto& opp = frame.tanks[1 - seat];
    const auto limit = [](double x) { return float(std::clamp(x, -1.5, 1.5)); };
    for (int k : {3, 7, 15}) {
        if (const auto* old = tracker.ago(frame, k)) {
            const auto& old_own = old->poses[seat];
            const auto& old_opp = old->poses[1 - seat];
            const auto own_delta = ego.project({own.x - old_own.x, own.y - old_own.y});
            const auto opp_delta = ego.project({opp.x - old_opp.x, opp.y - old_opp.y});
            out[0] = 1.0f;
            out[1] = limit(opp_delta.x / (k * speed));
            out[2] = limit(opp_delta.y / (k * speed));
            out[3] = limit(tt::detail::norm(opp.rotation - old_opp.rotation) / (10.0 * k));
            out[4] = limit(own_delta.x / (k * speed));
            if (k == 7) *own_lateral = limit(own_delta.y / (7.0 * speed));
        }
        out += 5;
    }
}
} // namespace v3_detail

inline void extract_v3_features(const PublicFrame& frame, const MazeCache& maze,
                                const v3_detail::Ballistics& paths, const V3SeatTracker& tracker,
                                int seat, int active_ticks, float* self, float* bullets, float* mask) {
    extract_features(frame, maze, paths.prefix, tracker, seat, self, bullets, mask);
    if (!tracker.own_latch_known) self[7] = 0.0f;
    if (!tracker.own_last_action_known) std::fill_n(self + 9, 3, 0.0f);
    // Keep the V2 clock formula while retaining real frame numbers for death age.
    const double fraction = std::min(1.0, double(active_ticks) / frame.max_frames);
    self[64] = float(1.0 - fraction);
    self[65] = float(fraction);

    const auto& walls = maze.geometry();
    v3_detail::aim_probes(walls, paths, seat, self + 100, self + 118);
    v3_detail::move_probes(frame, walls, paths, tracker, seat, self + 130, self + 139);
    v3_detail::ammo(frame, tracker, seat, self + 148);
    const auto& own = frame.tanks[seat];
    const Ego ego(own.rotation);
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j)
            self[154 + 5 * (i + 2) + j + 2] = v3_detail::wall_clearance(
                walls, v3_detail::grid_point({own.x, own.y}, ego, frame.scale, i, j));
    v3_detail::history(frame, tracker, seat, ego, walls.forward_speed, self + 179);
    self[195] = float(std::clamp(double(std::max(0, frame.max_frames - active_ticks)) / 900.0, 0.0, 1.0));
    self[196] = float(frame.max_frames) / 900.0f;
    self[197] = float(tracker.own_last_action_known);
    self[198] = float(tracker.own_latch_known);
    self[199] = tracker.contempt_c;
}

inline void extract_v3_features(const PublicFrame& frame, const MazeCache& maze,
                                const V3SeatTracker& tracker, int seat, int active_ticks,
                                float* self, float* bullets, float* mask) {
    const v3_detail::Ballistics paths(frame, maze.geometry(), tracker, seat);
    extract_v3_features(frame, maze, paths, tracker, seat, active_ticks, self, bullets, mask);
}
} // namespace v4
