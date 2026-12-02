#pragma once

#include "schema.hpp"
#include "tt/geometry.hpp"

namespace v4 {
struct VisiblePose {
    double x, y, rotation;
};

struct VisibleTank {
    double x, y, rotation;
    bool alive;
    std::int8_t bullets_fired;
};

struct VisibleBullet {
    double x, y, x_speed, y_speed;
    std::uint32_t id;
    std::int16_t lifetime;
    std::uint8_t owner;
    bool has_bounced;
};

struct PublicFrame {
    int w, h;
    double scale, half, display_scale;
    int reachable_count;
    std::uint8_t cells[120];
    std::uint64_t frame, round_start_frame;
    int max_frames;
    VisibleTank tanks[2];
    VisibleBullet bullets[MAX_BULLETS];
    int bullet_count;
};

struct SeatTracker {
    int own_last_action = IDLE_ACTION;
    bool own_trigger_released = true;
    VisiblePose prev[2]{};
    bool has_prev = false;
    bool opp_fired_last_frame = false;
    std::int64_t first_death_frame = -1;

    void reset() { *this = SeatTracker{}; }

    // Observe the transition from the frame used to choose the action to its successor.
    void observe(const PublicFrame& before, const PublicFrame& after, int seat,
                 int delivered_action) {
        if (before.round_start_frame != after.round_start_frame) reset();
        const bool adjacent = before.round_start_frame == after.round_start_frame &&
                              after.frame == before.frame + 1;
        has_prev = adjacent;
        opp_fired_last_frame = false;
        if (!adjacent) return;

        for (int p = 0; p < 2; ++p) {
            const auto& tank = before.tanks[p];
            prev[p] = {tank.x, tank.y, tank.rotation};
            if (first_death_frame < 0 && tank.alive && !after.tanks[p].alive)
                first_death_frame = static_cast<std::int64_t>(after.frame);
        }

        // A new bullet is appended in ID order and cannot leave on its birth tick.
        // ID comparison also handles firing and losing a different bullet on one tick.
        bool fired[2]{};
        const auto last_id = before.bullet_count ? before.bullets[before.bullet_count - 1].id : 0;
        for (int i = after.bullet_count - 1; i >= 0 && after.bullets[i].id > last_id; --i)
            fired[after.bullets[i].owner] = true;
        opp_fired_last_frame = fired[1 - seat];
        own_last_action = delivered_action;
        if (before.tanks[seat].alive) {
            if (!(delivered_action & 1)) own_trigger_released = true;
            else if (before.tanks[seat].bullets_fired < 5 && fired[seat])
                own_trigger_released = false;
        }
    }
};

inline void prewarm_footprints() {
    const tt::Round temporary{};
    (void)tt::detail::footprint(temporary, 0.0);
}
} // namespace v4
