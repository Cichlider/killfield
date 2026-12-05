#pragma once

#include "g4_schema.hpp"
#include "v3_features.hpp"

#include <bit>
#include <immintrin.h>

namespace v4 {

class G4MazeExt : public MazeCache {
    inline static constexpr int cells = tt::Round::max_cells;
    inline static constexpr tt::Point directions[] = {{-1,0}, {1,0}, {0,-1}, {0,1}};
    std::array<std::array<int, 4>, cells> neighbors_{};

    int unique_first_edge(int src, int dst) const {
        const int dist = bfs_dist[src][dst];
        if (dist <= 0) return -1;
        int edge = -1;
        for (int d = 0; d < 4; ++d) {
            const int nb = neighbors_[src][d];
            if (nb < 0 || bfs_dist[nb][dst] != dist - 1) continue;
            if (edge >= 0) return -1;
            edge = d;
        }
        return edge;
    }

public:
    std::array<std::array<bool, 4>, cells> bridge_edge{};

    void rebuild(const PublicFrame& frame) {
        MazeCache::rebuild(frame);
        const auto& w = geometry();
        const int count = w.w * w.h;
        for (int i = 0; i < count; ++i) {
            const int x = i / w.h, y = i % w.h;
            neighbors_[i] = {
                x > 0 && !w.left(x, y) ? i - w.h : -1,
                x+1 < w.w && !w.left(x+1, y) ? i + w.h : -1,
                y > 0 && !w.bottom(x, y-1) ? i - 1 : -1,
                y+1 < w.h && !w.bottom(x, y) ? i + 1 : -1
            };
        }
        bridge_edge = {};
        int entered[cells]{}, low[cells]{}, clock = 0;
        const auto visit = [&](auto&& self, int src, int parent) -> void {
            entered[src] = low[src] = ++clock;
            for (int d = 0; d < 4; ++d) {
                const int nb = neighbors_[src][d];
                if (nb < 0 || nb == parent) continue;
                if (entered[nb]) {
                    low[src] = std::min(low[src], entered[nb]);
                    continue;
                }
                self(self, nb, src);
                low[src] = std::min(low[src], low[nb]);
                if (low[nb] > entered[src])
                    bridge_edge[src][d] = bridge_edge[nb][d ^ 1] = true;
            }
        };
        for (int i = 0; i < count; ++i)
            if (!entered[i]) visit(visit, i, -1);
    }

    tt::Point third_step(int src, int dst) const {
        const int dist = bfs_dist[src][dst];
        if (dist <= 2) return {};
        tt::Point sum{};
        int exits = 0;
        for (int nb : neighbors_[src]) {
            if (nb < 0 || bfs_dist[nb][dst] != dist - 1) continue;
            const auto step = second_step(nb, dst);
            sum.x += step.x;
            sum.y += step.y;
            ++exits;
        }
        return {sum.x / exits, sum.y / exits};
    }

    tt::Point voronoi(int src, int dst) const {
        const auto& w = geometry();
        const auto& a = bfs_dist[src];
        const auto& b = bfs_dist[dst];
        int own = 0, opp = 0;
        for (int i = 0; i < w.w * w.h; ++i) {
            own += a[i] >= 0 && a[i] < b[i];
            opp += b[i] >= 0 && b[i] < a[i];
        }
        const double count = std::max(1, w.reachable_count);
        return {own / count, opp / count};
    }

    bool is_bridge_chokepoint(int src, int dst) const {
        const int edge = unique_first_edge(src, dst);
        return edge >= 0 && bridge_edge[src][edge];
    }

    double alt_flank_detour(int src, int dst) const {
        const int edge = unique_first_edge(src, dst);
        if (edge < 0) return 0.0;
        if (bridge_edge[src][edge]) return 1.0;
        const int blocked = neighbors_[src][edge];
        const int original = bfs_dist[src][dst], limit = original + 12;
        int dist[cells], queue[cells]{src};
        std::fill_n(dist, cells, -1);
        dist[src] = 0;
        int tail = 1;
        for (int head = 0; head < tail; ++head) {
            const int cell = queue[head], next_dist = dist[cell] + 1;
            if (next_dist > limit) break;
            for (int nb : neighbors_[cell]) {
                if (nb < 0 || dist[nb] >= 0 || (cell == src && nb == blocked)) continue;
                if (nb == dst) return (next_dist - original) / 12.0;
                dist[nb] = next_dist;
                queue[tail++] = nb;
            }
        }
        return 1.0;
    }

    PathStep cover_1step(int src, tt::Point enemy) const {
        PathStep result;
        for (int d = 0; d < 4; ++d) {
            const int nb = neighbors_[src][d];
            if (nb < 0 || muzzle_los(*this, center(nb), enemy)) continue;
            result.direction.x += directions[d].x;
            result.direction.y += directions[d].y;
            ++result.exits;
        }
        if (result.exits) {
            result.direction.x /= result.exits;
            result.direction.y /= result.exits;
        }
        return result;
    }
};

// The legacy tracker is a public-only subobject and can be passed directly
// to the V3 extractor, including after activating compatibility mid-round.
struct G4SeatTracker : V3SeatTracker {
    int own_move_streak = 0;
    std::uint32_t fire_mask_30t[2]{};
    int dir_flips_8t[2]{};
    std::uint8_t flip_mask_8t[2]{};
    bool fired_this_tick[2]{};

    void reset(const PublicFrame& frame, float contempt = 0.0f, bool player = true) {
        *this = G4SeatTracker{};
        V3SeatTracker::reset(frame, contempt, player);
    }

    int shots_last_30t(int seat) const { return std::popcount(fire_mask_30t[seat]); }

    void observe(const PublicFrame& before, const PublicFrame& after, int seat, int action) {
        const bool delivered = action >= 0 && action < G4_NUM_ACTIONS;
        const bool new_round = before.round_start_frame != after.round_start_frame;
        if (new_round || after.frame != before.frame + 1) {
            reset(after, contempt_c, new_round && delivered);
            return;
        }
        if (!ago(before, 0)) reset(before, contempt_c, false);
        const auto* older = ago(before, 1);
        for (int p = 0; p < 2; ++p) {
            bool flip = false;
            if (older) {
                const auto& a = older->poses[p];
                const auto& b = before.tanks[p];
                const auto& c = after.tanks[p];
                const double v0 = dot({b.x-a.x, b.y-a.y}, Ego(b.rotation).fwd);
                const double v1 = dot({c.x-b.x, c.y-b.y}, Ego(c.rotation).fwd);
                const double r0 = tt::detail::norm(b.rotation-a.rotation);
                const double r1 = tt::detail::norm(c.rotation-b.rotation);
                const auto opposite = [](double x, double y, double eps) {
                    return (x < -eps && y > eps) || (x > eps && y < -eps);
                };
                flip = opposite(v0, v1, before.scale * 1e-10) || opposite(r0, r1, 0);
            }
            flip_mask_8t[p] = std::uint8_t((flip_mask_8t[p] << 1) | flip);
            dir_flips_8t[p] = std::popcount(flip_mask_8t[p]);
        }
        own_move_streak = !delivered ? 0 :
            (own_last_action_known && own_last_action/2 == action/2)
                ? std::min(16, own_move_streak+1) : 1;
        V3SeatTracker::observe(before, after, seat, action);
        for (int p = 0; p < 2; ++p) {
            fired_this_tick[p] = frames_since_shot[p] == 0;
            fire_mask_30t[p] = ((fire_mask_30t[p] << 1) | fired_this_tick[p]) & 0x3fffffffU;
        }
    }
};

namespace g4_detail {
inline constexpr int live_ticks = 30, dodge_ticks = 18, trap_ticks = 24, wide_ticks = 40;
inline constexpr int aim_offsets[] = {-30, -20, -10, 0, 10, 20, 30};
inline constexpr int straight = 3;

struct Flight {
    detail::FlightSample samples[live_ticks];
    int length = 0;
};

struct Live {
    detail::Prediction prediction;
    Flight flight;
    int next_bounce = live_ticks;
};

inline double distance_sq(const tt::Tank& tank, double x, double y) {
    const double dx = x - tank.x, dy = y - tank.y;
    return dx*dx + dy*dy;
}

inline Live trace_live(const tt::Round& walls, const tt::Tank (&targets)[2], tt::Bullet b) {
    Live out{};
    const int horizon = std::min<int>(b.lifetime, detail::CPA_FRAMES);
    out.flight.length = std::min(horizon, live_ticks);
    const double radius_sq = (0.35 * walls.scale) * (0.35 * walls.scale);
    bool first_hit = true;
    int bounces = 0;
    for (int t = 0; t <= horizon; ++t) {
        if (t) {
            tt::Events events;
            events.size = 0;
            tt::detail::fly<tt::Mode::exact>(walls, b, events);
            bounces += events.size;
            if (t <= live_ticks) {
                out.flight.samples[t-1] = {b.x, b.y, b.has_bounced};
                if (events.size) out.next_bounce = std::min(out.next_bounce, t);
            }
        }
        for (int p = 0; p < 2; ++p) {
            if (!detail::can_harm(b, targets[p], p)) continue;
            auto& c = out.prediction.closest[p];
            const double d2 = distance_sq(targets[p], b.x, b.y);
            if (d2 < c.distance_sq) {
                c.distance_sq = d2;
                c.frame = t;
                c.position = {b.x, b.y};
                c.velocity = {b.x_speed, b.y_speed};
            }
            if (t && !c.hit && d2 <= radius_sq && tt::detail::in_shape(walls, targets[p], b.x, b.y)) {
                c.hit = true;
                if (first_hit) {
                    out.prediction.bounces_before_hit = bounces;
                    first_hit = false;
                }
            }
        }
    }
    return out;
}

inline detail::AimProbe trace_shot(const tt::Round& walls, const tt::Tank& shooter,
                                   const tt::Tank& target, int seat, int delta,
                                   int horizon, Flight* path = nullptr) {
    detail::AimProbe out;
    out.target_frame = out.shooter_frame = horizon;
    if (!shooter.alive) return out;
    const auto dir = tt::detail::motion(tt::detail::norm(shooter.rotation + delta));
    const double x = shooter.x + dir.x * walls.scale * 4.5 / 16.0;
    const double y = shooter.y + dir.y * walls.scale * 4.5 / 16.0;
    if (walls.hit(x, y)) return out;
    out.muzzle_clear = true;
    const double scale = walls.scale / 50.0;
    const double speed = (4.5 / 7.0) * scale;
    tt::Bullet b{x, y, delta ? dir.x * 4.5 / 7.0 * scale : dir.x * speed,
                 delta ? dir.y * 4.5 / 7.0 * scale : dir.y * speed,
                 0, 250, std::uint8_t(seat), false};
    if (path) path->length = std::min(horizon, trap_ticks);
    const bool straight_probe = delta == 0;
    const bool can_hit_target = target.alive || straight_probe;
    const double radius_sq = (0.35 * walls.scale) * (0.35 * walls.scale);
    int bounces = 0;
    for (int t = 1; t <= horizon; ++t) {
        tt::Events events;
        events.size = 0;
        tt::detail::fly<tt::Mode::exact>(walls, b, events);
        bounces += events.size;
        if (path && t <= path->length) path->samples[t-1] = {b.x, b.y, b.has_bounced};
        const double d2 = distance_sq(target, b.x, b.y);
        if (straight_probe) out.distance_sq = std::min(out.distance_sq, d2);
        if (!out.hits_target && can_hit_target && d2 <= radius_sq &&
            tt::detail::in_shape(walls, target, b.x, b.y)) {
            out.hits_target = true;
            out.target_frame = t;
            out.bounces_before_target = bounces;
        }
        if (b.has_bounced && !out.hits_shooter && distance_sq(shooter, b.x, b.y) <= radius_sq &&
            tt::detail::in_shape(walls, shooter, b.x, b.y)) {
            out.hits_shooter = true;
            out.shooter_frame = t;
        }
        if (!straight_probe && (out.hits_target || !can_hit_target) && out.hits_shooter &&
            (!path || t >= path->length)) break;
    }
    return out;
}

struct BankShot {
    int angle = 0, score = 50, bounces = 0;
    void consider(int delta, const detail::AimProbe& shot) {
        const int candidate = std::abs(delta)/10 + shot.target_frame;
        // Angles are visited in ascending absolute value, so ties retain the first.
        if (shot.hits_target && (!angle || candidate < score))
            *this = {delta, candidate, shot.bounces_before_target};
    }
};

inline float wall_clearance(const tt::Round& walls, tt::Point q) {
    const double radius = 0.25 * walls.scale;
    const double edge = std::min({q.x, q.y, walls.w*walls.scale-q.x, walls.h*walls.scale-q.y});
    if (edge <= 0.0) return 0.0f;
    const double bound = std::min(radius, edge);
    double best_sq = bound * bound;
    const auto& nearby = walls.nearby(q.x, q.y);
    for (int i = 0; i < nearby.size; ++i) {
        const auto& r = walls.rects[nearby.ids[i]];
        const double dx = std::max({r.x0-q.x, 0.0, q.x-r.x1});
        const double dy = std::max({r.y0-q.y, 0.0, q.y-r.y1});
        best_sq = std::min(best_sq, dx*dx + dy*dy);
    }
    return float(std::sqrt(best_sq) / radius);
}
} // namespace g4_detail

struct G4Ballistics {
    tt::Tank targets[2]{};
    g4_detail::Live live[G4_MAX_BULLETS];
    detail::AimProbe aim[2][7];
    g4_detail::Flight shots[2][7];
    g4_detail::BankShot bank_safe[2][2], bank_any[2][2];
    bool close;

    G4Ballistics(const PublicFrame& frame, const G4MazeExt& maze)
        : close(std::hypot(frame.tanks[0].x - frame.tanks[1].x,
                           frame.tanks[0].y - frame.tanks[1].y) < 4.0 * frame.scale) {
        using namespace g4_detail;
        const auto& walls = maze.geometry();
        for (int p = 0; p < 2; ++p) {
            const auto& t = frame.tanks[p];
            targets[p].x = t.x;
            targets[p].y = t.y;
            targets[p].rotation = t.rotation;
            targets[p].alive = t.alive;
        }
        for (int k = 0; k < frame.bullet_count; ++k)
            live[k] = trace_live(walls, targets, detail::simulation_bullet(frame.bullets[k]));

        const int bfs = maze.bfs_dist[maze.cell(targets[0].x, targets[0].y)]
                                     [maze.cell(targets[1].x, targets[1].y)];
        for (int p = 0; p < 2; ++p) {
            const auto& own = targets[p];
            const auto& opp = targets[1-p];
            aim[p][straight] = trace_shot(walls, own, opp, p, 0, detail::CPA_FRAMES, &shots[p][straight]);
            if (!close || !own.alive) continue;
            for (int i = 0; i < 7; ++i) {
                if (i == straight) continue;
                auto* path = opp.alive && frame.tanks[p].bullets_fired < 5 ? &shots[p][i] : nullptr;
                aim[p][i] = trace_shot(walls, own, opp, p, aim_offsets[i], 30, path);
            }
            if (bfs < 0 || bfs > 5 || !opp.alive) continue;
            for (int side = 0; side < 2; ++side) {
                for (int angle = 40; angle <= 90; angle += 10) {
                    const int delta = side == 0 ? -angle : angle;
                    const auto probe = trace_shot(walls, own, opp, p, delta, wide_ticks);
                    bank_any[p][side].consider(delta, probe);
                    if (!probe.hits_shooter) bank_safe[p][side].consider(delta, probe);
                }
            }
        }
    }
};

namespace g4_detail {
struct Moves {
    float dodge[9], arcs[8], threat[9], trap[9], checkmate[9];
};

inline bool hits(const tt::Round& walls, const tt::Tank& tank,
                 const detail::FlightSample& b, double radius_sq) {
    return distance_sq(tank, b.x, b.y) <= radius_sq && tt::detail::in_shape(walls, tank, b.x, b.y);
}

inline bool can_fire(const PublicFrame& frame, const G4SeatTracker& tracker, int seat) {
    const auto& tank = frame.tanks[seat];
    return tank.alive && tank.bullets_fired < 5 && tracker.own_latch_known && tracker.own_trigger_released;
}

struct Hazards {
    struct Tick {
        double x[G4_MAX_BULLETS], y[G4_MAX_BULLETS];
        int count = 0;
    } ticks[live_ticks];
    int horizon = 0;

    void add(const Flight& path, bool bounce) {
        if (!path.length || (bounce && !path.samples[path.length-1].has_bounced)) return;
        for (int t = 0; t < path.length; ++t) {
            const auto& b = path.samples[t];
            if (bounce && !b.has_bounced) continue;
            auto& q = ticks[t];
            q.x[q.count] = b.x;
            q.y[q.count++] = b.y;
        }
        horizon = std::max(horizon, path.length);
    }

    bool hit(const tt::Round& walls, const tt::Tank& tank, double radius_sq, int tick) const {
        const auto& q = ticks[tick];
        const auto x = _mm256_set1_pd(tank.x), y = _mm256_set1_pd(tank.y);
        const auto radius = _mm256_set1_pd(radius_sq);
        int k = 0;
        for (; k+4 <= q.count; k += 4) {
            const auto dx = _mm256_sub_pd(_mm256_loadu_pd(q.x+k), x);
            const auto dy = _mm256_sub_pd(_mm256_loadu_pd(q.y+k), y);
            const auto squared = _mm256_add_pd(_mm256_mul_pd(dx,dx), _mm256_mul_pd(dy,dy));
            unsigned nearby = _mm256_movemask_pd(_mm256_cmp_pd(squared,radius,_CMP_LE_OQ));
            while (nearby) {
                const int i = k + std::countr_zero(nearby);
                if (tt::detail::in_shape(walls, tank, q.x[i], q.y[i])) return true;
                nearby &= nearby-1;
            }
        }
        for (; k < q.count; ++k)
            if (distance_sq(tank, q.x[k], q.y[k]) <= radius_sq &&
                tt::detail::in_shape(walls, tank, q.x[k], q.y[k])) return true;
        return false;
    }
};

inline Moves move_probes(const PublicFrame& frame, const tt::Round& walls,
                         const G4Ballistics& paths, int seat, bool own_fire, bool opp_fire) {
    Moves out;
    for (auto* result : {out.dodge, out.threat, out.trap, out.checkmate}) std::fill_n(result, 9, 1.0f);
    std::fill_n(out.arcs, 8, 1.0f);
    auto own = paths.targets[seat];
    if (!own.alive) return out;

    Hazards live;
    for (int k = 0; k < frame.bullet_count; ++k)
        live.add(paths.live[k].flight, frame.bullets[k].owner == seat);
    const auto& shots = paths.shots[1-seat];
    const auto& own_shot = paths.shots[seat][straight];
    const auto& opp_shot = shots[straight];
    const auto& opp = frame.tanks[1-seat];
    const bool threaten = paths.close && opp.alive && opp.bullets_fired < 5;
    const bool trap = paths.close && own_fire && own_shot.length &&
                      own_shot.samples[own_shot.length-1].has_bounced;
    const bool checkmate = paths.close && opp_fire && opp_shot.length;
    int threat_horizon = 0;
    if (threaten)
        for (int k = 0; k < 7; ++k)
            if (shots[k].length)
                threat_horizon = std::max(threat_horizon, shots[k].length + std::abs(aim_offsets[k])/10);
    threat_horizon = std::min(threat_horizon, dodge_ticks);
    if (!live.horizon && !threat_horizon && !trap && !checkmate) return out;
    own.pose_clear = !tt::detail::touches(walls, own);
    const double radius_sq = (0.35 * walls.scale) * (0.35 * walls.scale);
    tt::Tank arc_prefix[8];
    int live_hit[9];

    // Each move is advanced once. Independent hazards use the same pose at each tick.
    for (int m = 0; m < 9; ++m) {
        auto tank = own;
        tank.input = action_bits(m*2);
        const bool arc = m == 1 || m == 7;
        int live_end = std::min(live.horizon, arc ? live_ticks : paths.close ? trap_ticks : dodge_ticks);
        int threat_end = threat_horizon, own_end = trap ? own_shot.length : 0;
        int opp_end = checkmate ? std::min(opp_shot.length, dodge_ticks) : 0;
        int hit_live = live_ticks, hit_threat = dodge_ticks, hit_own = trap_ticks, hit_opp = dodge_ticks;
        for (int t = 0; t < std::max({live_end, threat_end, own_end, opp_end}); ++t) {
            tt::detail::move_tank<tt::Mode::exact>(walls, tank);
            if (t < live_end && live.hit(walls, tank, radius_sq, t)) {
                hit_live = t;
                live_end = 0;
                if (hit_live < dodge_ticks) opp_end = 0;
                if (hit_live < trap_ticks) own_end = 0;
            }
            if (t < threat_end) {
                for (int k = 0; k < 7; ++k) {
                    const int u = t - std::abs(aim_offsets[k])/10;
                    if (u < 0 || u >= shots[k].length || !hits(walls, tank, shots[k].samples[u], radius_sq))
                        continue;
                    hit_threat = t;
                    threat_end = 0;
                    break;
                }
            }
            if (t < own_end && own_shot.samples[t].has_bounced &&
                hits(walls, tank, own_shot.samples[t], radius_sq)) {
                hit_own = t;
                own_end = 0;
            }
            if (t < opp_end && hits(walls, tank, opp_shot.samples[t], radius_sq)) {
                hit_opp = t;
                opp_end = 0;
            }
            if (t == 3) {
                if (m == 6) arc_prefix[2] = tank;
                if (m == 8) arc_prefix[3] = tank;
                if (m == 0) arc_prefix[6] = tank;
                if (m == 2) arc_prefix[7] = tank;
            } else if (t == 8) {
                if (m == 6) arc_prefix[4] = tank;
                if (m == 8) arc_prefix[5] = tank;
            }
        }
        live_hit[m] = hit_live;
        out.dodge[m] = std::min(hit_live, dodge_ticks) / float(dodge_ticks);
        out.threat[m] = hit_threat / float(dodge_ticks);
        if (paths.close) out.trap[m] = std::min(hit_live, hit_own) / float(trap_ticks);
        out.checkmate[m] = std::min(hit_live, hit_opp) / float(dodge_ticks);
        if (arc) out.arcs[m == 7 ? 0 : 1] = hit_live / float(live_ticks);
    }

    if (live.horizon) {
        constexpr int prefix_move[]{7,1,6,8,6,8,0,2};
        for (int i = 2; i < 8; ++i) {
            const int turn_ticks = i == 4 || i == 5 ? 9 : 4;
            const int initial_hit = live_hit[prefix_move[i]];
            if (initial_hit < turn_ticks) {
                out.arcs[i] = initial_hit / float(live_ticks);
                continue;
            }
            if (live.horizon <= turn_ticks) continue;
            auto tank = arc_prefix[i];
            tank.input = action_bits(encode_action(i < 6 ? 1 : -1, 0, false));
            for (int t = turn_ticks; t < live.horizon; ++t) {
                tt::detail::move_tank<tt::Mode::exact>(walls, tank);
                if (live.hit(walls, tank, radius_sq, t)) {
                    out.arcs[i] = t / float(live_ticks);
                    break;
                }
            }
        }
    }
    return out;
}

inline void bullet_tokens(const PublicFrame& frame, const G4Ballistics& paths,
                          int seat, const Ego& ego, tt::Point here, tt::Point there,
                          float* out, float* mask, detail::Closest (&closest)[2], int& threats) {
    const double s = frame.scale, speed = (4.5 / 7.0) * (s / 50.0);
    const int enemy = 1-seat;
    for (int k = 0; k < frame.bullet_count; ++k) {
        const auto& b = frame.bullets[k];
        const auto& live = paths.live[k];
        const auto& cs = live.prediction.closest[seat];
        const auto& co = live.prediction.closest[enemy];
        const bool harm_own = frame.tanks[seat].alive && (b.owner != seat || b.has_bounced);
        const bool harm_opp = frame.tanks[enemy].alive && (b.owner != enemy || b.has_bounced);
        const auto rel = displacement({b.x, b.y}, here);
        const auto pos = ego.project(rel);
        const auto vel = ego.project({b.x_speed, b.y_speed});
        const auto opp_pos = ego.project(displacement({b.x, b.y}, there));
        const auto cpa_pos = [&](const detail::Closest& c, tt::Point target) {
            return c.distance_sq < NO_WALL ? ego.project(displacement(c.position, target)) : tt::Point{};
        };
        const auto cpa_vel = [&](const detail::Closest& c) {
            return c.distance_sq < NO_WALL ? ego.project(c.velocity) : tt::Point{};
        };
        const auto sp = cpa_pos(cs, here), sv = cpa_vel(cs);
        const auto op = cpa_pos(co, there), ov = cpa_vel(co);
        const auto clip = [s](double x) { return float(std::clamp(x/s, -3.0, 3.0)); };
        const double d = std::hypot(rel.x, rel.y);
        const float token[] = {
            float(pos.x/(6*s)), float(pos.y/(6*s)), float(vel.x/speed), float(vel.y/speed),
            float(b.owner == seat), float(b.has_bounced), float(harm_own), float(harm_opp),
            b.lifetime / 250.0f, cs.time_feature(), cs.distance_feature(s), float(cs.hit),
            co.time_feature(), co.distance_feature(s), float(co.hit),
            live.prediction.bounces_before_hit / 3.0f, clip(sp.x), clip(sp.y),
            float(sv.x/speed), float(sv.y/speed),
            float(opp_pos.x/(6*s)), float(opp_pos.y/(6*s)), clip(op.x), clip(op.y),
            float(ov.x/speed), float(ov.y/speed), live.next_bounce / 30.0f,
            d > 1e-6 ? float(std::clamp(-dot(rel, {b.x_speed, b.y_speed})/(d*speed), -1.0, 1.0)) : 0.0f
        };
        static_assert(std::size(token) == G4_BULLET_DIM);
        std::copy_n(token, G4_BULLET_DIM, out + k*G4_BULLET_DIM);
        mask[k] = 1.0f;
        threats += harm_own;
        if (cs.more_urgent_than(closest[0])) closest[0] = cs;
        if (co.distance_sq < closest[1].distance_sq) closest[1] = co;
    }
    std::fill(out + frame.bullet_count*G4_BULLET_DIM, out + G4_MAX_BULLETS*G4_BULLET_DIM, 0.0f);
    std::fill(mask + frame.bullet_count, mask + G4_MAX_BULLETS, 0.0f);
}

inline void write_features(const PublicFrame& frame, const G4MazeExt& maze, const G4Ballistics& paths,
                           const G4SeatTracker& tracker, int seat, int active_ticks,
                           const Moves& own_moves, const Moves& opp_moves,
                           float* self, float* bullets, float* mask) {
    const int enemy = 1-seat;
    const auto& own = frame.tanks[seat];
    const auto& opp = frame.tanks[enemy];
    const auto& walls = maze.geometry();
    const Ego ego(own.rotation), enemy_ego(opp.rotation);
    const tt::Point here{own.x, own.y}, there{opp.x, opp.y};
    const double s = frame.scale, speed = walls.forward_speed;
    const int src = maze.cell(own.x, own.y), dst = maze.cell(opp.x, opp.y);
    float* out = self;
    const auto put = [&](double value) { *out++ = float(value); };
    const auto pair = [&](tt::Point p, double divisor = 1.0) { put(p.x/divisor); put(p.y/divisor); };
    const auto previous = [&](int p) {
        const auto& now = frame.tanks[p];
        const auto& old = tracker.prev[p];
        pair(ego.project(tracker.has_prev ? tt::Point{now.x-old.x, now.y-old.y} : tt::Point{}), speed);
        put(tracker.has_prev ? tt::detail::norm(now.rotation-old.rotation)/10.0 : 0.0);
    };

    // Own and opponent motion [0, 28).
    pair(ego.project(displacement(here, maze.center(src))), s);
    previous(seat);
    put(tracker.has_prev);
    put((5-own.bullets_fired)/5.0);
    put(tracker.own_latch_known && tracker.own_trigger_released);
    put(own.alive);
    const int action = tracker.own_last_action;
    put(tracker.own_last_action_known ? action/6 - 1 : 0);
    put(tracker.own_last_action_known ? (action%6)/2 - 1 : 0);
    put(tracker.own_last_action_known ? action&1 : 0);
    put(tracker.own_last_action_known ? std::min(tracker.own_move_streak, 16)/16.0 : 0.0);
    put(tracker.has_prev ? std::min(2.0, std::hypot(own.x-tracker.prev[seat].x,
                                                   own.y-tracker.prev[seat].y)/speed) : 0.0);

    const auto rel = displacement(there, here), local = ego.project(rel);
    const double dist = std::hypot(rel.x, rel.y), inv = dist > 0 ? 1.0/dist : 0.0;
    const double angle = tt::detail::norm(opp.rotation-own.rotation)*tt::deg;
    pair(local, 6*s);
    put(dist/(6*s));
    pair(local, dist > 0 ? dist : 1.0);
    put(std::cos(angle));
    put(std::sin(angle));
    put(-dot(enemy_ego.fwd, rel)*inv);
    previous(enemy);
    put((5-opp.bullets_fired)/5.0);
    put(tracker.opp_fired_last_frame);
    put(opp.alive);

    // Topology and cover [28, 54).
    const int bfs = maze.bfs_dist[src][dst];
    const auto nav = maze.shortest_step(src, dst);
    put(bfs >= 0 ? bfs/24.0 : -1.0);
    put(bfs >= 0 ? std::clamp(bfs/std::max(dist/s, 0.5)-1.0, -1.0, 6.0) : 0.0);
    pair(ego.project(nav.direction));
    put(nav.exits/4.0);
    pair(ego.project(maze.second_step(src, dst)));
    pair(ego.project(maze.third_step(src, dst)));
    pair(ego.project(maze.shortest_step(dst, src).direction));
    put(maze.cell_degree[src]/4.0);
    put(maze.cell_degree[dst]/4.0);
    put(maze.deadend_depth[src]/6.0);
    put(maze.deadend_depth[dst]/6.0);
    pair(maze.voronoi(src, dst));
    put(maze.is_bridge_chokepoint(src, dst));
    put(maze.alt_flank_detour(src, dst));
    const bool both_live = own.alive && opp.alive;
    const auto cover = both_live ? maze.cover_1step(src, there) : MazeCache::PathStep{};
    put(cover.exits > 0);
    pair(ego.project(cover.direction));
    put(both_live && maze.cover_1step(dst, here).exits > 0);
    const auto from = muzzle(frame, seat);
    put(muzzle_los(maze, from, there));
    put(!walls.hit(from.x, from.y));
    put(straight_shot(frame, maze, seat, from));

    // Wall rays and clearance grids [54, 112).
    constexpr double a = 0.92387953251128676, b = 0.38268343236508977, c = 0.70710678118654752;
    constexpr tt::Point rays[] = {{1,0},{a,b},{c,c},{b,a},{0,1},{-b,a},{-c,c},{-a,b},
                                   {-1,0},{-a,-b},{-c,-c},{-b,-a},{0,-1},{b,-a},{c,-c},{a,-b}};
    const double limit = 4*s;
    const auto ray = [&](tt::Point p, const Ego& e, int r) {
        return std::min(maze.wall_distance(Ray(p, e.direction(rays[r])), limit), limit)/limit;
    };
    for (int r = 0; r < 16; ++r) put(ray(here, ego, r));
    for (int r = 0; r < 16; r += 2) put(opp.alive ? ray(there, enemy_ego, r) : 0.0);
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j)
            put(wall_clearance(walls, v3_detail::grid_point(here, ego, s, i, j)));
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            put(opp.alive ? wall_clearance(walls, v3_detail::grid_point(there, enemy_ego, s, i, j)) : 0.0);

    // Arena, clock and threat summary [112, 135).
    for (auto d : {ego.fwd, tt::Point{-ego.fwd.x, -ego.fwd.y}, ego.right, tt::Point{-ego.right.x, -ego.right.y}})
        put(detail::boundary_distance(frame, here, d)/(12*s));
    put(frame.w/12.0); put(frame.h/10.0); put(s/100.0);
    put(20.0/std::max(1, frame.reachable_count));
    put(std::clamp((frame.max_frames-active_ticks)/900.0, 0.0, 1.0));
    put(std::min(1.0, double(active_ticks)/frame.max_frames));
    put(frame.max_frames/900.0);
    put(tracker.contempt_c);
    const bool settling = !both_live;
    const bool known = settling && (own.alive || opp.alive) && tracker.first_death_frame >= 0;
    const auto age = known ? frame.frame - std::uint64_t(tracker.first_death_frame) : 0;
    put(settling && (!known || age < 75));
    put(known);
    put(known ? (75-std::min<std::uint64_t>(75, age))/75.0 : 0.0);
    put(tracker.own_last_action_known);
    put(tracker.own_latch_known);
    put(frame.bullet_count/10.0);
    detail::Closest closest[2];
    int threats = 0;
    bullet_tokens(frame, paths, seat, ego, here, there, bullets, mask, closest, threats);
    put(threats/5.0);
    for (const auto& cpa : closest) {
        put(cpa.time_feature());
        put(cpa.distance_feature(s));
    }

    // Aim probes [135, 194).
    for (int p : {seat, enemy}) {
        const auto& aim = paths.aim[p][straight];
        put(aim.hits_target);
        put(aim.target_frame/60.0);
        put(std::min(std::sqrt(aim.distance_sq)/s, 2.0));
        put(std::min(aim.bounces_before_target, 3)/3.0);
        if (p == seat) {
            put(aim.hits_shooter);
            put(aim.shooter_frame/60.0);
        } else {
            put(aim.muzzle_clear);
        }
    }
    for (int p : {seat, enemy})
        for (int k = 0; k < 7; ++k) {
            if (k == straight) continue;
            const auto& aim = paths.aim[p][k];
            put(aim.hits_target);
            put(aim.hits_target ? aim.target_frame/30.0 : 1.0);
            if (p == seat) put(aim.hits_shooter);
        }
    for (int p : {seat, enemy})
        for (const auto& shot : (p == seat ? paths.bank_safe[p] : paths.bank_any[p])) {
            put(shot.angle != 0);
            put(std::sin(shot.angle*tt::deg));
            put(shot.angle ? std::cos(shot.angle*tt::deg) : 0.0);
            put(std::min(1.0, shot.score/50.0));
            if (p == seat) put(std::min(shot.bounces, 3)/3.0);
        }

    // Escape, ammo cadence and public history [194, 272).
    for (const auto* group : {own_moves.dodge, own_moves.arcs, own_moves.threat, own_moves.trap, opp_moves.dodge}) {
        const int n = group == own_moves.arcs ? 8 : 9;
        out = std::copy_n(group, n, out);
    }
    const auto safe_count = [](const auto& values) {
        return std::count_if(std::begin(values), std::end(values), [](float x) { return x >= 1.0f-1e-6f; });
    };
    const bool checkmate = paths.close && both_live && can_fire(frame, tracker, seat);
    put(checkmate ? (9-safe_count(opp_moves.checkmate))/9.0 : 0.0);
    put(checkmate ? *std::max_element(opp_moves.checkmate, opp_moves.checkmate+9) : 1.0);
    put(checkmate ? *std::max_element(own_moves.trap, own_moves.trap+9) : 1.0);
    put(safe_count(opp_moves.dodge)/9.0);

    int life[2]{250,250}, count[2]{}, bounced[2]{};
    for (int k = 0; k < frame.bullet_count; ++k) {
        const auto& bullet = frame.bullets[k];
        life[bullet.owner] = std::min(life[bullet.owner], int(bullet.lifetime));
        ++count[bullet.owner];
        bounced[bullet.owner] += bullet.has_bounced;
    }
    for (int p : {seat, enemy}) {
        put(frame.tanks[p].bullets_fired >= 5 ? life[p]/250.0 : 0.0);
        put(count[p] ? life[p]/250.0 : 0.0);
        put(bounced[p]/5.0);
        put(std::min<std::uint64_t>(tracker.frames_since_shot[p], 30)/30.0);
        put(std::min(tracker.shots_last_30t(p), 5)/5.0);
    }
    v3_detail::history(frame, tracker, seat, ego, speed, out);
    out += 16;
    const auto* prev = tracker.ago(frame, 1);
    const auto* older = tracker.ago(frame, 2);
    if (prev && older) {
        const auto& p = prev->poses[enemy];
        const auto& q = older->poses[enemy];
        const tt::Point acceleration{(opp.x-p.x)-(p.x-q.x), (opp.y-p.y)-(p.y-q.y)};
        put(std::clamp(dot(acceleration, ego.fwd)/speed, -2.0, 2.0));
        put(std::clamp((tt::detail::norm(opp.rotation-p.rotation)-tt::detail::norm(p.rotation-q.rotation))/20.0,
                       -2.0, 2.0));
    } else {
        put(0); put(0);
    }
    put(tracker.dir_flips_8t[seat]/8.0);
    put(tracker.dir_flips_8t[enemy]/8.0);
    assert(out == self + G4_SELF_DIM);
}
} // namespace g4_detail

inline void extract_g4_features(const PublicFrame& frame, const G4MazeExt& maze,
                                const G4SeatTracker& tracker, int seat, int active_ticks,
                                float* self, float* bullets, float* mask) {
    const G4Ballistics paths(frame, maze);
    const bool fire = g4_detail::can_fire(frame, tracker, seat);
    const auto own = g4_detail::move_probes(frame, maze.geometry(), paths, seat, fire, false);
    const auto opp = g4_detail::move_probes(frame, maze.geometry(), paths, 1-seat, false, fire);
    g4_detail::write_features(frame, maze, paths, tracker, seat, active_ticks, own, opp, self, bullets, mask);
}

inline void extract_g4_both(const PublicFrame& frame, const G4MazeExt& maze,
                            const G4SeatTracker (&trackers)[2], int active_ticks,
                            float* self, float* bullets, float* mask, const G4Ballistics& paths) {
    const bool fire[] = {g4_detail::can_fire(frame, trackers[0], 0),
                         g4_detail::can_fire(frame, trackers[1], 1)};
    const g4_detail::Moves moves[] = {
        g4_detail::move_probes(frame, maze.geometry(), paths, 0, fire[0], fire[1]),
        g4_detail::move_probes(frame, maze.geometry(), paths, 1, fire[1], fire[0])
    };
    for (int p = 0; p < 2; ++p)
        g4_detail::write_features(frame, maze, paths, trackers[p], p, active_ticks, moves[p], moves[1-p],
            self + p*G4_SELF_DIM, bullets + p*G4_MAX_BULLETS*G4_BULLET_DIM, mask + p*G4_MAX_BULLETS);
}

inline void extract_g4_both(const PublicFrame& frame, const G4MazeExt& maze,
                            const G4SeatTracker (&trackers)[2], int active_ticks,
                            float* self, float* bullets, float* mask) {
    const G4Ballistics paths(frame, maze);
    extract_g4_both(frame, maze, trackers, active_ticks, self, bullets, mask, paths);
}
} // namespace v4
