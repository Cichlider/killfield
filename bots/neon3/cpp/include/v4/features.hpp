#pragma once

#include "maze_cache.hpp"
#include "tt/simulator.hpp"

namespace v4 {
inline constexpr int SELF_AIM_HITS_OPP = 78;
inline constexpr int SELF_AIM_T_OPP = 79;
inline constexpr int SELF_AIM_SELF_SUICIDE = 82;
inline constexpr int DODGE_9 = 91;
inline constexpr int DODGE_MOVES = NUM_ACTIONS / 2;
static_assert(DODGE_9 + DODGE_MOVES == SELF_DIM);

inline tt::Point displacement(tt::Point to, tt::Point from) {
    return {to.x - from.x, to.y - from.y};
}

inline double dot(tt::Point a, tt::Point b) { return a.x * b.x + a.y * b.y; }

struct Ego {
    tt::Point fwd, right;

    explicit Ego(double rotation)
        : fwd{std::sin(rotation * tt::deg), -std::cos(rotation * tt::deg)},
          right{-fwd.y, fwd.x} {}

    tt::Point project(tt::Point world) const { return {dot(world, fwd), dot(world, right)}; }
    tt::Point direction(tt::Point relative) const {
        return {relative.x * fwd.x + relative.y * right.x,
                relative.x * fwd.y + relative.y * right.y};
    }
};

inline tt::Point muzzle(const PublicFrame& frame, int seat) {
    const auto& tank = frame.tanks[seat];
    const auto dir = tt::detail::motion(tank.rotation);
    return {tank.x + dir.x * frame.scale * 4.5 / 16.0,
            tank.y + dir.y * frame.scale * 4.5 / 16.0};
}

inline bool muzzle_los(const MazeCache& maze, tt::Point from, tt::Point to) {
    const auto delta = displacement(to, from);
    const double distance = std::hypot(delta.x, delta.y);
    if (distance == 0.0) return !maze.geometry().hit(from.x, from.y);
    const Ray ray(from, {delta.x / distance, delta.y / distance});
    return maze.wall_distance(ray, distance) == NO_WALL;
}

inline bool straight_shot(const PublicFrame& frame, const MazeCache& maze, int seat,
                          tt::Point from) {
    const auto& target = frame.tanks[1 - seat];
    if (!target.alive) return false;
    const auto dir = tt::detail::motion(frame.tanks[seat].rotation);
    const auto target_right = tt::detail::hull(target.rotation);
    const tt::Point target_back{-target_right.y, target_right.x};
    const auto delta = displacement(from, {target.x, target.y});
    const Ray local({dot(delta, target_right), dot(delta, target_back)},
                    {dot(dir, target_right), dot(dir, target_back)});
    const double s = frame.display_scale;
    const double limit = 6.0 * frame.scale;
    const double hit = std::min(local.entry({-30.5*s, -40.5*s, 30.5*s, 40.5*s}, limit),
                                local.entry({-8.5*s, -55.0*s, 8.5*s, 0.0}, limit));
    return hit < NO_WALL && maze.wall_distance(Ray(from, dir), hit) == NO_WALL;
}

namespace detail {
inline constexpr int CPA_FRAMES = 60;
inline constexpr int DODGE_FRAMES = 12;
inline constexpr int SETTLING_FRAMES = 75;

inline bool can_harm(const tt::Bullet& bullet, const tt::Tank& target, int seat) {
    return target.alive && (bullet.owner != seat || bullet.has_bounced);
}

inline tt::Bullet simulation_bullet(const VisibleBullet& bullet) {
    return {bullet.x, bullet.y, bullet.x_speed, bullet.y_speed, bullet.id,
            bullet.lifetime, bullet.owner, bullet.has_bounced};
}

struct Closest {
    double distance_sq = NO_WALL;
    tt::Point position{}, velocity{};
    int frame = CPA_FRAMES;
    bool hit = false;

    float time_feature() const { return float(frame) / CPA_FRAMES; }
    float distance_feature(double scale) const {
        return distance_sq < NO_WALL ? float(std::sqrt(distance_sq) / scale) : -1.0f;
    }

    bool more_urgent_than(const Closest& other) const {
        if (hit != other.hit) return hit;
        if (hit && frame != other.frame) return frame < other.frame;
        return distance_sq < other.distance_sq;
    }
};

struct Prediction {
    Closest closest[2];
    int bounces_before_hit = 0;
};

struct FlightSample {
    double x, y;
    bool has_bounced;
};
using BulletTrajectory = FlightSample[DODGE_FRAMES];
using Trajectories = BulletTrajectory[MAX_BULLETS];

// Wall-only flight on a local bullet copy. Targets keep their current pose.
// CPA samples frame endpoints, including t=0; hits start at t=1 as in the engine.
inline Prediction predict(const tt::Round& walls, tt::Bullet bullet, const tt::Tank (&targets)[2],
                          BulletTrajectory& trajectory) {
    Prediction result{};
    const int horizon = std::min<int>(CPA_FRAMES, bullet.lifetime);
    int bounces = 0;
    bool first_hit = true;
    for (int t = 0; t <= horizon; ++t) {
        if (t != 0) {
            tt::Events events;
            events.size = 0;
            tt::detail::fly<tt::Mode::exact>(walls, bullet, events);
            bounces += events.size;
            if (t <= DODGE_FRAMES)
                trajectory[t - 1] = {bullet.x, bullet.y, bullet.has_bounced};
        }
        for (int p = 0; p < 2; ++p) {
            if (!can_harm(bullet, targets[p], p)) continue;
            auto& c = result.closest[p];
            const double dx = bullet.x - targets[p].x, dy = bullet.y - targets[p].y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < c.distance_sq) {
                c.distance_sq = d2;
                c.frame = t;
                c.position = {bullet.x, bullet.y};
                c.velocity = {bullet.x_speed, bullet.y_speed};
            }
            if (t != 0 && !c.hit && tt::detail::in_shape(walls, targets[p], bullet.x, bullet.y)) {
                c.hit = true;
                if (first_hit) {
                    result.bounces_before_hit = bounces;
                    first_hit = false;
                }
            }
        }
    }
    return result;
}

struct AimProbe {
    bool muzzle_clear = false;
    bool hits_target = false;
    bool hits_shooter = false;
    int target_frame = CPA_FRAMES;
    int shooter_frame = CPA_FRAMES;
    int bounces_before_target = 0;
    double distance_sq = NO_WALL;
};

inline AimProbe probe_aim(const tt::Round& walls, const tt::Tank& shooter, const tt::Tank& target,
                          tt::Point from, double bullet_speed, int seat, bool check_suicide) {
    AimProbe result;
    if (!shooter.alive || walls.hit(from.x, from.y)) return result;
    result.muzzle_clear = true;
    const auto direction = tt::detail::motion(shooter.rotation);
    tt::Bullet bullet{from.x, from.y, direction.x * bullet_speed, direction.y * bullet_speed,
                      0, 250, static_cast<std::uint8_t>(seat), false};
    int bounces = 0;
    for (int t = 1; t <= CPA_FRAMES; ++t) {
        tt::Events events;
        events.size = 0;
        tt::detail::fly<tt::Mode::exact>(walls, bullet, events);
        bounces += events.size;
        const auto delta = displacement({bullet.x, bullet.y}, {target.x, target.y});
        result.distance_sq = std::min(result.distance_sq, dot(delta, delta));
        if (!result.hits_target && tt::detail::in_shape(walls, target, bullet.x, bullet.y)) {
            result.hits_target = true;
            result.target_frame = t;
            result.bounces_before_target = bounces;
        }
        if (check_suicide && bullet.has_bounced && !result.hits_shooter &&
            tt::detail::in_shape(walls, shooter, bullet.x, bullet.y)) {
            result.hits_shooter = true;
            result.shooter_frame = t;
        }
    }
    return result;
}

// One public frame's wall paths can be reused for both seats.
struct Ballistics {
    tt::Tank targets[2]{};
    Prediction predictions[MAX_BULLETS];
    Trajectories trajectories;
    AimProbe aim[2];

    Ballistics(const PublicFrame& frame, const tt::Round& walls, int seat = -1) {
        for (int p = 0; p < 2; ++p) {
            const auto& tank = frame.tanks[p];
            targets[p].x = tank.x;
            targets[p].y = tank.y;
            targets[p].rotation = tank.rotation;
            targets[p].alive = tank.alive;
        }
        for (int k = 0; k < frame.bullet_count; ++k)
            predictions[k] = predict(walls, simulation_bullet(frame.bullets[k]), targets, trajectories[k]);
        const double speed = (4.5 / 7.0) * (frame.scale / 50.0);
        for (int p = 0; p < 2; ++p)
            aim[p] = probe_aim(walls, targets[p], targets[1 - p], muzzle(frame, p),
                               speed, p, seat == -1 || p == seat);
    }
};

inline void dodge_survival(const PublicFrame& frame, const tt::Round& walls, const tt::Tank& own,
                           int seat, const Trajectories& trajectories, float* out) {
    std::fill_n(out, DODGE_MOVES, 1.0f);
    if (frame.bullet_count == 0 || !own.alive) return;
    for (int m = 0; m < DODGE_MOVES; ++m) {
        auto tank = own;
        tank.input = action_bits(m * 2);
        int survived = 0;
        for (; survived < DODGE_FRAMES; ++survived) {
            tt::detail::move_tank<tt::Mode::exact>(walls, tank);
            bool hit = false;
            for (int k = 0; k < frame.bullet_count; ++k) {
                const auto& b = frame.bullets[k];
                if (survived >= b.lifetime) continue;
                const auto& sample = trajectories[k][survived];
                if ((b.owner != seat || sample.has_bounced) &&
                    tt::detail::in_shape(walls, tank, sample.x, sample.y)) {
                    hit = true;
                    break;
                }
            }
            if (hit) break;
        }
        out[m] = float(survived) / DODGE_FRAMES;
    }
}

inline double boundary_distance(const PublicFrame& frame, tt::Point from, tt::Point dir) {
    const double x = dir.x == 0.0 ? NO_WALL :
                     ((dir.x > 0.0 ? frame.w * frame.scale : 0.0) - from.x) / dir.x;
    const double y = dir.y == 0.0 ? NO_WALL :
                     ((dir.y > 0.0 ? frame.h * frame.scale : 0.0) - from.y) / dir.y;
    return std::max(0.0, std::min(x, y));
}
} // namespace detail

inline void extract_features(const PublicFrame& frame, const MazeCache& maze,
                             const detail::Ballistics& ballistics, const SeatTracker& tracker,
                             int seat, float* out_self,
                             float* out_bullets, float* out_mask10) {
    const auto& own = frame.tanks[seat];
    const auto& opp = frame.tanks[1 - seat];
    const tt::Point here{own.x, own.y}, there{opp.x, opp.y};
    const Ego ego(own.rotation), enemy_ego(opp.rotation);
    const int src = maze.cell(own.x, own.y), dst = maze.cell(opp.x, opp.y);
    const double scale = frame.scale;
    const double forward_speed = 4.0 * (scale / 50.0);
    const double bullet_speed = (4.5 / 7.0) * (scale / 50.0);
    const double delta_angle = tt::detail::norm(opp.rotation - own.rotation) * tt::deg;
    const auto& walls = maze.geometry();
    float* out = out_self;
    auto put = [&](double value) { *out++ = float(value); };
    auto pair = [&](tt::Point point, double denom) {
        put(point.x / denom);
        put(point.y / denom);
    };
    auto velocity = [&](int p) {
        const auto& tank = frame.tanks[p];
        const auto& prev = tracker.prev[p];
        const auto diff = tracker.has_prev ? displacement({tank.x, tank.y}, {prev.x, prev.y}) : tt::Point{};
        pair(ego.project(diff), forward_speed);
        put(tracker.has_prev ? tt::detail::norm(tank.rotation - prev.rotation) / 10.0 : 0.0);
    };

    // Own state [0, 12).
    pair(ego.project(displacement(here, maze.center(src))), scale);
    velocity(seat);
    put(tracker.has_prev);
    put((5 - own.bullets_fired) / 5.0);
    put(tracker.own_trigger_released);
    put(own.alive);
    put(tracker.own_last_action / 6 - 1);
    put((tracker.own_last_action % 6) / 2 - 1);
    put(tracker.own_last_action & 1);

    // Visible opponent [12, 26).
    const auto relative_world = displacement(there, here);
    const auto relative = ego.project(relative_world);
    const double distance = std::hypot(relative_world.x, relative_world.y);
    const double inv_distance = distance > 0.0 ? 1.0 / distance : 0.0;
    pair(relative, 6.0 * scale);
    put(distance / (6.0 * scale));
    put(relative.x * inv_distance);
    put(relative.y * inv_distance);
    put(std::cos(delta_angle));
    put(std::sin(delta_angle));
    put(-dot(enemy_ego.fwd, relative_world) * inv_distance);
    put(relative.x * inv_distance);
    velocity(1 - seat);
    put((5 - opp.bullets_fired) / 5.0);
    put(tracker.opp_fired_last_frame);

    // Topology and muzzle geometry [26, 40).
    const int bfs = maze.bfs_dist[src][dst];
    const auto nav = maze.shortest_step(src, dst);
    const auto reverse_nav = maze.shortest_step(dst, src);
    put(bfs >= 0 ? bfs / 24.0 : -1.0);
    put(bfs >= 0 ? bfs / std::max(distance / scale, 0.5) - 1.0 : 0.0);
    pair(ego.project(nav.direction), 1.0);
    put(nav.exits / 4.0);
    pair(ego.project(reverse_nav.direction), 1.0);
    put(maze.cell_degree[src] / 4.0);
    put(maze.cell_degree[dst] / 4.0);
    put(maze.deadend_depth[src] / 6.0);
    put(maze.deadend_depth[dst] / 6.0);
    const auto from = muzzle(frame, seat);
    put(muzzle_los(maze, from, there));
    put(!walls.hit(from.x, from.y));
    put(straight_shot(frame, maze, seat, from));

    // Wall rays [40, 56), clockwise from the nose.
    constexpr double a = 0.92387953251128676, b = 0.38268343236508977;
    constexpr double c = 0.70710678118654752;
    constexpr tt::Point rays[] = {
        {1,0}, {a,b}, {c,c}, {b,a}, {0,1}, {-b,a}, {-c,c}, {-a,b},
        {-1,0}, {-a,-b}, {-c,-c}, {-b,-a}, {0,-1}, {b,-a}, {c,-c}, {a,-b}
    };
    const double ray_limit = 4.0 * scale;
    for (auto dir : rays) {
        const auto wall = maze.wall_distance(Ray(here, ego.direction(dir)), ray_limit);
        put(std::min(wall, ray_limit) / ray_limit);
    }

    // Arena context [56, 64).
    const tt::Point cardinal[] = {ego.fwd, {-ego.fwd.x, -ego.fwd.y},
                                  ego.right, {-ego.right.x, -ego.right.y}};
    for (auto dir : cardinal) put(detail::boundary_distance(frame, here, dir) / (12.0 * scale));
    put(frame.w / 12.0);
    put(frame.h / 10.0);
    put(scale / 100.0);
    put(20.0 / std::max(1, frame.reachable_count));

    const auto& targets = ballistics.targets;
    int threats = 0;
    detail::Closest closest[2];
    for (int k = 0; k < frame.bullet_count; ++k) {
        const auto bullet = detail::simulation_bullet(frame.bullets[k]);
        const bool harm_own = detail::can_harm(bullet, targets[seat], seat);
        const bool harm_opp = detail::can_harm(bullet, targets[1 - seat], 1 - seat);
        const auto& prediction = ballistics.predictions[k];
        const auto& cs = prediction.closest[seat];
        const auto& co = prediction.closest[1 - seat];
        const auto pos = ego.project(displacement({bullet.x, bullet.y}, here));
        const auto vel = ego.project({bullet.x_speed, bullet.y_speed});
        tt::Point cpa_pos{}, cpa_vel{};
        if (cs.distance_sq < NO_WALL) {
            cpa_pos = ego.project(displacement(cs.position, here));
            cpa_vel = ego.project(cs.velocity);
        }
        const float token[] = {
            float(pos.x / (6.0 * scale)), float(pos.y / (6.0 * scale)),
            float(vel.x / bullet_speed), float(vel.y / bullet_speed),
            float(bullet.owner == seat), float(bullet.has_bounced), float(harm_own), float(harm_opp),
            bullet.lifetime / 250.0f,
            cs.time_feature(), cs.distance_feature(scale), float(cs.hit),
            co.time_feature(), co.distance_feature(scale), float(co.hit),
            prediction.bounces_before_hit / 3.0f,
            float(std::clamp(cpa_pos.x / scale, -3.0, 3.0)),
            float(std::clamp(cpa_pos.y / scale, -3.0, 3.0)),
            float(cpa_vel.x / bullet_speed), float(cpa_vel.y / bullet_speed)
        };
        static_assert(std::size(token) == BULLET_DIM);
        std::copy_n(token, BULLET_DIM, out_bullets + k * BULLET_DIM);
        out_mask10[k] = 1.0f;
        threats += harm_own;
        if (cs.more_urgent_than(closest[seat])) closest[seat] = cs;
        if (co.distance_sq < closest[1 - seat].distance_sq) closest[1 - seat] = co;
    }
    std::fill(out_bullets + frame.bullet_count * BULLET_DIM,
              out_bullets + MAX_BULLETS * BULLET_DIM, 0.0f);
    std::fill(out_mask10 + frame.bullet_count, out_mask10 + MAX_BULLETS, 0.0f);

    // Clock and threat summary [64, 76). With two dead tanks the first death
    // alone cannot determine the engine's restarted freeze countdown.
    const double elapsed = double(frame.frame - frame.round_start_frame);
    const double fraction = std::min(1.0, elapsed / frame.max_frames);
    const bool settling = !own.alive || !opp.alive;
    const bool settling_known = settling && (own.alive || opp.alive) && tracker.first_death_frame >= 0;
    const auto death_age = settling_known ? frame.frame - std::uint64_t(tracker.first_death_frame) : 0;
    put(1.0 - fraction);
    put(fraction);
    put(settling && (!settling_known || death_age < detail::SETTLING_FRAMES));
    put(settling_known);
    put(settling_known ? (detail::SETTLING_FRAMES -
                         std::min<std::uint64_t>(detail::SETTLING_FRAMES, death_age)) /
                         double(detail::SETTLING_FRAMES) : 0.0);
    put(own.alive);
    put(opp.alive);
    put(frame.bullet_count / 10.0);
    put(threats / 5.0);
    put(closest[seat].time_feature());
    put(closest[seat].distance_feature(scale));
    put(closest[1 - seat].time_feature());

    // Second BFS step [76, 78).
    pair(ego.project(maze.second_step(src, dst)), 1.0);

    // Current headings only. Keep flying through hits to probe the entire wall path.
    assert(out == out_self + SELF_AIM_HITS_OPP);
    const auto& own_aim = ballistics.aim[seat];
    put(own_aim.hits_target);
    put(double(own_aim.target_frame) / detail::CPA_FRAMES);
    put(std::min(std::sqrt(own_aim.distance_sq) / scale, 2.0));
    put(std::min(own_aim.bounces_before_target, 3) / 3.0);
    put(own_aim.hits_shooter);
    put(double(own_aim.shooter_frame) / detail::CPA_FRAMES);

    const auto& opp_aim = ballistics.aim[1 - seat];
    put(opp_aim.hits_target);
    put(double(opp_aim.target_frame) / detail::CPA_FRAMES);
    put(std::min(std::sqrt(opp_aim.distance_sq) / scale, 2.0));
    put(std::min(opp_aim.bounces_before_target, 3) / 3.0);
    put(opp_aim.muzzle_clear);

    put(closest[1 - seat].distance_feature(scale));
    const auto& prev = tracker.prev[seat];
    put(tracker.has_prev ? std::min(2.0, std::hypot(own.x - prev.x, own.y - prev.y) / forward_speed)
                         : 0.0);
    assert(out == out_self + DODGE_9);
    detail::dodge_survival(frame, walls, targets[seat], seat, ballistics.trajectories, out);
}

inline void extract_features(const PublicFrame& frame, const MazeCache& maze,
                             const SeatTracker& tracker, int seat, float* out_self,
                             float* out_bullets, float* out_mask10) {
    const detail::Ballistics ballistics(frame, maze.geometry(), seat);
    extract_features(frame, maze, ballistics, tracker, seat, out_self, out_bullets, out_mask10);
}
} // namespace v4
