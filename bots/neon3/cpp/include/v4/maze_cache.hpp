#pragma once

#include "public_frame.hpp"

namespace v4 {
inline constexpr double NO_WALL = std::numeric_limits<double>::infinity();

struct Ray {
    tt::Point origin, direction, inverse;

    Ray(tt::Point from, tt::Point unit)
        : origin(from), direction(unit),
          inverse{unit.x == 0.0 ? 0.0 : 1.0 / unit.x,
                  unit.y == 0.0 ? 0.0 : 1.0 / unit.y} {}

    double entry(const tt::Rect& rect, double limit) const {
        double near = 0.0;
        auto slab = [&](double p, double d, double inv, double lo, double hi) {
            if (d == 0.0) return lo <= p && p <= hi;
            double a = (lo - p) * inv;
            double b = (hi - p) * inv;
            if (d < 0.0) std::swap(a, b);
            near = std::max(near, a);
            limit = std::min(limit, b);
            return near <= limit;
        };
        if (slab(origin.x, direction.x, inverse.x, rect.x0, rect.x1) &&
            slab(origin.y, direction.y, inverse.y, rect.y0, rect.y1))
            return near;
        return NO_WALL;
    }
};

class MazeCache {
    static constexpr int cells = tt::Round::max_cells;
    static constexpr std::uint8_t absent = 255;
    static constexpr tt::Point directions[4] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    tt::Round geometry_{};
    std::uint8_t neighbors_[cells][4]{};

    // Reproduce Round's merged, thickened wall ordering and two spatial indexes.
    void build_geometry(const PublicFrame& frame) {
        auto& r = geometry_;
        r.w = frame.w;
        r.h = frame.h;
        r.scale = frame.scale;
        r.half = frame.half;
        r.display_scale = frame.display_scale;
        r.scale_id = r.scale == 400.0 / (r.h + 0.125) ? r.h - 4 : 7 + r.w - 4;
        r.forward_speed = 4.0 * (r.scale / 50.0);
        r.backup_speed = 2.5 * (r.scale / 50.0);
        r.reachable_count = frame.reachable_count;
        std::copy_n(frame.cells, frame.w * frame.h, r.cells);
        r.rect_count = 0;
        for (auto& row : r.bins)
            for (auto& bin : row) bin.size = 0;
#if TT_OPT_LEVEL >= 5
        for (auto& row : r.flight_bins)
            for (auto& bin : row) bin = {255, 255};
#endif
        constexpr int pad = tt::Round::padding;
        const double margin = 0.32 * r.scale + 1.0;
        const double flight_margin = 0.09 * r.scale + 1.0;
        auto add = [&](int x0, int y0, int x1, int y1) {
            const tt::Rect wall{
                std::floor(x0 * r.scale) - r.half, std::floor(y0 * r.scale) - r.half,
                std::floor(x1 * r.scale) + r.half, std::floor(y1 * r.scale) + r.half
            };
            const auto id = static_cast<std::uint8_t>(r.rect_count);
            r.rects[r.rect_count++] = wall;
            auto bucket = [](double p) { return int(std::floor((p + pad) / tt::Round::bin_size)); };
            const int bx0 = std::max(0, bucket(wall.x0 - margin));
            const int bx1 = std::min(tt::Round::nx - 1, bucket(wall.x1 + margin));
            for (int y = std::max(0, bucket(wall.y0 - margin));
                 y <= std::min(tt::Round::ny - 1, bucket(wall.y1 + margin)); ++y) {
                for (int x = bx0; x <= bx1; ++x) {
                    auto& bin = r.bins[y][x];
                    bin.ids[bin.size++] = id;
                }
            }
#if TT_OPT_LEVEL >= 5
            auto tile = [](double p) { return int(std::floor((p + pad) / 16)); };
            const int tx0 = std::max(0, tile(wall.x0 - flight_margin));
            const int tx1 = std::min(2 * tt::Round::nx - 1, tile(wall.x1 + flight_margin));
            for (int y = std::max(0, tile(wall.y0 - flight_margin));
                 y <= std::min(2 * tt::Round::ny - 1, tile(wall.y1 + flight_margin)); ++y) {
                for (int x = tx0; x <= tx1; ++x) {
                    auto& bin = r.flight_bins[y][x];
                    if (bin.first == 255) bin.first = id;
                    else bin.second = id;
                }
            }
#endif
        };
        for (int y = 0; y <= r.h; ++y) {
            int start = -1;
            for (int x = 0; x <= r.w; ++x) {
                const bool wall = x < r.w && (y == 0 || y == r.h || r.bottom(x, y - 1));
                if (wall && start < 0) start = x;
                if (!wall && start >= 0) {
                    add(start, y, x, y);
                    start = -1;
                }
            }
        }
        for (int x = 0; x <= r.w; ++x) {
            int start = -1;
            for (int y = 0; y <= r.h; ++y) {
                const bool wall = y < r.h && (x == 0 || x == r.w || r.left(x, y));
                if (wall && start < 0) start = y;
                if (!wall && start >= 0) {
                    add(x, start, x, y);
                    start = -1;
                }
            }
        }
    }

    void build_topology() {
        const auto& r = geometry_;
        const int count = r.w * r.h;
        cell_degree.fill(0);
        deadend_depth.fill(0);
        for (int x = 0; x < r.w; ++x) {
            for (int y = 0; y < r.h; ++y) {
                const int i = x * r.h + y;
                auto& n = neighbors_[i];
                n[0] = x > 0 && !r.left(x, y) ? i - r.h : absent;
                n[1] = x + 1 < r.w && !r.left(x + 1, y) ? i + r.h : absent;
                n[2] = y > 0 && !r.bottom(x, y - 1) ? i - 1 : absent;
                n[3] = y + 1 < r.h && !r.bottom(x, y) ? i + 1 : absent;
                for (auto neighbor : n) cell_degree[i] += neighbor != absent;
            }
        }
        for (auto& row : bfs_dist) row.fill(-1);
        std::uint8_t queue[cells];
        for (int source = 0; source < count; ++source) {
            auto& distance = bfs_dist[source];
            distance[source] = 0;
            queue[0] = static_cast<std::uint8_t>(source);
            int tail = 1;
            for (int head = 0; head < tail; ++head) {
                const auto cell = queue[head];
                for (auto next : neighbors_[cell]) {
                    if (next == absent || distance[next] >= 0) continue;
                    distance[next] = distance[cell] + 1;
                    queue[tail++] = next;
                }
            }
        }
        // A cul-de-sac's depth counts edges back to its first junction.
        // A component without a junction has no such depth.
        for (int leaf = 0; leaf < count; ++leaf) {
            if (cell_degree[leaf] != 1) continue;
            int length = 0, previous = -1, current = leaf;
            do {
                queue[length++] = static_cast<std::uint8_t>(current);
                for (auto next : neighbors_[current]) {
                    if (next == absent || next == previous) continue;
                    previous = current;
                    current = next;
                    break;
                }
            } while (cell_degree[current] == 2);
            if (cell_degree[current] >= 3)
                for (int i = 0; i < length; ++i) deadend_depth[queue[i]] = length - i;
        }
    }

public:
    std::array<std::array<std::int8_t, cells>, cells> bfs_dist{};
    std::array<std::uint8_t, cells> cell_degree{}, deadend_depth{};

    void rebuild(const PublicFrame& frame) {
        build_geometry(frame);
        build_topology();
    }

    const tt::Round& geometry() const { return geometry_; }

    int cell(double x, double y) const {
        const auto& r = geometry_;
        const int cx = int(std::clamp(std::floor(x / r.scale), 0.0, double(r.w - 1)));
        const int cy = int(std::clamp(std::floor(y / r.scale), 0.0, double(r.h - 1)));
        return cx * r.h + cy;
    }

    tt::Point center(int index) const {
        const auto& r = geometry_;
        return {(index / r.h + 0.5) * r.scale, (index % r.h + 0.5) * r.scale};
    }

    struct PathStep {
        tt::Point direction{};
        int exits = 0;
    };

    PathStep shortest_step(int source, int target) const {
        PathStep result;
        const int distance = bfs_dist[source][target];
        if (distance <= 0) return result;
        for (int d = 0; d < 4; ++d) {
            const auto next = neighbors_[source][d];
            if (next == absent || bfs_dist[next][target] != distance - 1) continue;
            result.direction.x += directions[d].x;
            result.direction.y += directions[d].y;
            ++result.exits;
        }
        result.direction.x /= result.exits;
        result.direction.y /= result.exits;
        return result;
    }

    tt::Point second_step(int source, int target) const {
        const int distance = bfs_dist[source][target];
        if (distance <= 1) return {};
        tt::Point direction{};
        int exits = 0;
        for (const auto next : neighbors_[source]) {
            if (next == absent || bfs_dist[next][target] != distance - 1) continue;
            const auto step = shortest_step(next, target).direction;
            direction.x += step.x;
            direction.y += step.y;
            ++exits;
        }
        return {direction.x / exits, direction.y / exits};
    }

    int next_cell(int source, int target, tt::Point preferred) const {
        const int distance = bfs_dist[source][target];
        if (distance <= 0) return source;
        int best = source;
        double alignment = -NO_WALL;
        for (int d = 0; d < 4; ++d) {
            const auto next = neighbors_[source][d];
            if (next == absent || bfs_dist[next][target] != distance - 1) continue;
            const auto dir = directions[d];
            const double score = dir.x * preferred.x + dir.y * preferred.y;
            if (score > alignment) {
                alignment = score;
                best = next;
            }
        }
        return best;
    }

    // Traverse the nearby bins, then intersect the original wall rectangles.
    // A bin's conservative margin covers wall contacts exactly on a bin boundary.
    double wall_distance(const Ray& ray, double length) const {
        const auto& r = geometry_;
        constexpr int pad = tt::Round::padding, width = tt::Round::bin_size;
        const auto [x, y] = ray.origin;
        const auto [dx, dy] = ray.direction;
        int bx = (int(std::floor(x)) + pad) / width;
        int by = (int(std::floor(y)) + pad) / width;
        double nearest = NO_WALL;
        if (x < -pad || y < -pad || bx >= tt::Round::nx || by >= tt::Round::ny) {
            for (int i = 0; i < r.rect_count; ++i)
                nearest = std::min(nearest, ray.entry(r.rects[i], std::min(length, nearest)));
            return nearest;
        }
        const int sx = dx < 0.0 ? -1 : 1;
        const int sy = dy < 0.0 ? -1 : 1;
        double next_x = dx == 0.0 ? NO_WALL : ((bx + (sx > 0)) * width - pad - x) / dx;
        double next_y = dy == 0.0 ? NO_WALL : ((by + (sy > 0)) * width - pad - y) / dy;
        const double step_x = width * std::abs(ray.inverse.x);
        const double step_y = width * std::abs(ray.inverse.y);
        std::uint64_t tested[2]{};
        while (bx >= 0 && bx < tt::Round::nx && by >= 0 && by < tt::Round::ny) {
            const auto& bin = r.bins[by][bx];
            for (int i = 0; i < bin.size; ++i) {
                const unsigned id = bin.ids[i];
                const auto bit = std::uint64_t{1} << (id % 64);
                if (tested[id / 64] & bit) continue;
                tested[id / 64] |= bit;
                nearest = std::min(nearest, ray.entry(r.rects[id], std::min(length, nearest)));
            }
            if (std::min(length, nearest) <= std::min(next_x, next_y)) break;
            if (next_x < next_y) {
                bx += sx;
                next_x += step_x;
            } else {
                by += sy;
                next_y += step_y;
            }
        }
        return nearest;
    }
};
} // namespace v4
