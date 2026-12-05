#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <limits>

#ifdef __FAST_MATH__
#error "请关闭 fast-math 并使用 -ffp-contract=off"
#endif
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);

// 低等级仅用于复现逐项优化的测速。
#ifndef TT_OPT_LEVEL
#define TT_OPT_LEVEL 5
#endif
static_assert(TT_OPT_LEVEL>=0 && TT_OPT_LEVEL<=5);

namespace tt {

struct Rng {
    std::uint32_t state;
    static Rng seeded(std::uint32_t seed) noexcept {
        auto v = (seed ^ 0x9e3779b9u) * 0x85ebca6bu;
        return {(v ^ (v >> 13)) * 0xc2b2ae35u};
    }
    std::uint32_t next() noexcept {
        auto t = (state += 0x6d2b79f5u);
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return t ^ (t >> 14);
    }
    int range(unsigned n) noexcept {
        return int((std::uint64_t(next()) * n) >> 32);
    }
};

struct Point { double x, y; };
struct Rect { double x0, y0, x1, y1; };
struct Cell { std::uint8_t x, y; };
inline constexpr double deg = std::numbers::pi / 180.0;

struct Round {
    static constexpr int max_cells = 12 * 10;
    static constexpr int nx = 26, ny = 17, bin_size = 32, padding = 64;
    struct Nearby { std::uint8_t size, ids[8]; };
    struct FlightBin { std::uint8_t first, second; };

    std::uint32_t key{}, next_rng{};
    int w{}, h{}, reachable_count{}, rect_count{}, scale_id{};
    double scale{}, half{}, display_scale{}, forward_speed{}, backup_speed{};
    Cell spawn[2]{};
    double initial_rotation[2]{};
    std::uint8_t cells[max_cells]{};  // 位 0 为下墙，位 1 为左墙
    Cell reachable[max_cells]{};
    std::int16_t reachable_index[max_cells]{};
    Rect rects[128]{};
    Nearby bins[ny][nx]{};
#if TT_OPT_LEVEL >= 5
    FlightBin flight_bins[2*ny][2*nx]{};
#endif

    bool bottom(int x, int y) const { return (cells[x*h+y] & 1) != 0; }
    bool left(int x, int y) const { return (cells[x*h+y] & 2) != 0; }

    // 原始顺序、重复边界、反向竖边均可由迷宫无损恢复。
    template<class Fn> void wall_segments(Fn emit) const {
        auto line = [&](int x0, int y0, int x1, int y1) {
            emit(Rect{std::floor(x0*scale), std::floor(y0*scale),
                      std::floor(x1*scale), std::floor(y1*scale)});
        };
        for (int x=0; x<w; ++x) for (int y=0; y<h; ++y) {
            if (bottom(x,y)) line(x,y+1,x+1,y+1);
            if (left(x,y)) line(x,y,x,y+1);
        }
        for (int x=0; x<w; ++x) { line(x,0,x+1,0); line(x,h,x+1,h); }
        for (int y=0; y<h; ++y) { line(0,y+1,0,y); line(w,y+1,w,y); }
    }

    const Nearby& nearby(double x, double y) const {
        static constexpr Nearby empty{};
        if (!(x >= -padding && y >= -padding &&
              x < nx*bin_size-padding && y < ny*bin_size-padding)) return empty;
        // 先取整再平移，避免最右/下端附近的浮点加法进位。
        int bx = (int(std::floor(x)) + padding) / bin_size;
        int by = (int(std::floor(y)) + padding) / bin_size;
        return bins[by][bx];
    }
    bool hit(const Nearby& list, double x, double y) const {
        for (unsigned j=0; j<list.size; ++j) {
            const auto& r = rects[list.ids[j]];
            if (r.x0<=x && x<=r.x1 && r.y0<=y && y<=r.y1) return true;
        }
        return false;
    }
    bool hit(double x, double y) const { return hit(nearby(x,y),x,y); }
#if TT_OPT_LEVEL >= 5
    FlightBin flight_bin(double x,double y) const {
        // 合法弹道最远只会从场地飞出 250 * 0.09 * scale 像素。
        // 对负坐标向零取整的误差由建表时额外的一像素覆盖。
        unsigned bx=(unsigned(int(x))+padding)/16, by=(unsigned(int(y))+padding)/16;
        if(bx>=2*nx || by>=2*ny) return {255,255};
        return flight_bins[by][bx];
    }
#endif

    void generate(std::uint32_t rng_key) {
        key = rng_key;
        Rng rng{key};
        do {
            w = rng.range(9)+4;
            h = rng.range(7)+4;
            std::uint8_t temp[13][11];
            for (int x=0; x<=w; ++x) for (int y=0; y<=h; ++y) temp[x][y] = rng.range(4);
            for (int x=0; x<w; ++x) for (int y=0; y<h; ++y) {
                bool horizontal = temp[x][y+1]==2 || temp[x+1][y+1]==0;
                bool vertical = temp[x][y]==1 || temp[x][y+1]==3;
                cells[x*h+y] = horizontal | (vertical<<1);
            }
            spawn[0] = {std::uint8_t(rng.range(w)),std::uint8_t(rng.range(h))};
            flood();
        } while (reachable_count<4);
        int k;
        do { k=rng.range(reachable_count); } while (k==0);
        spawn[1] = reachable[k];
        for (double& angle : initial_rotation) {
            angle = rng.range(32)*11.25;
            if (angle>180.0) angle-=360.0;
        }
        next_rng = rng.state;
        scale = std::min(400.0/(h+0.125),692.0/(w+0.125));
        scale_id = scale==400.0/(h+0.125) ? h-4 : 7+w-4;
        half = std::floor(scale/16.0);
        display_scale = (0.55/100.0)*scale;
        forward_speed = 4.0*(scale/50.0);
        backup_speed = 2.5*(scale/50.0);
        build_index();
    }
private:
    void flood() {
        std::fill_n(reachable_index,w*h,-1);
        Cell stack[max_cells];
        int top=0;
        reachable_count=0;
        auto push = [&](int x,int y) {
            auto& index=reachable_index[x*h+y];
            if (index==-1) {
                index=-2;
                stack[top++]={std::uint8_t(x),std::uint8_t(y)};
            }
        };
        push(spawn[0].x,spawn[0].y);
        while (top) {
            auto [x,y] = stack[--top];
            reachable_index[x*h+y]=std::int16_t(reachable_count);
            reachable[reachable_count++]={x,y};
            if (x>0 && !left(x,y)) push(x-1,y);
            if (x+1<w && !left(x+1,y)) push(x+1,y);
            if (y>0 && !bottom(x,y-1)) push(x,y-1);
            if (y+1<h && !bottom(x,y)) push(x,y+1);
        }
    }
    void build_index() {
        for (auto& row : bins) for (auto& b : row) b.size=0;
#if TT_OPT_LEVEL >= 5
        for (auto& row : flight_bins) for(auto& b : row) b={255,255};
#endif
        rect_count=0;
        // 桶覆盖整个坦克探针环和一帧弹道。多留一像素吸收索引运算舍入。
        double margin=0.32*scale+1.0;
        auto add = [&](int x0,int y0,int x1,int y1) {
            Rect r{std::floor(x0*scale)-half,std::floor(y0*scale)-half,
                   std::floor(x1*scale)+half,std::floor(y1*scale)+half};
            assert(rect_count<int(std::size(rects)));
            rects[rect_count]=r;
            auto bucket=[](double p){return int(std::floor((p+padding)/bin_size));};
            for(int y=std::max(0,bucket(r.y0-margin)); y<=std::min(ny-1,bucket(r.y1+margin)); ++y)
                for(int x=std::max(0,bucket(r.x0-margin)); x<=std::min(nx-1,bucket(r.x1+margin)); ++x) {
                    auto& b=bins[y][x];
                    assert(b.size<std::size(b.ids));
                    b.ids[b.size++]=std::uint8_t(rect_count);
                }
#if TT_OPT_LEVEL >= 5
            // 16 像素加双侧弹程及墙厚小于最短格距。每轴至多一条墙。
            const double flight_margin=0.09*scale+1.0;
            auto tile=[](double p){return int(std::floor((p+padding)/16));};
            for(int y=std::max(0,tile(r.y0-flight_margin)); y<=std::min(2*ny-1,tile(r.y1+flight_margin)); ++y)
                for(int x=std::max(0,tile(r.x0-flight_margin)); x<=std::min(2*nx-1,tile(r.x1+flight_margin)); ++x) {
                    auto& b=flight_bins[y][x];
                    if(b.first==255) b.first=std::uint8_t(rect_count);
                    else { assert(b.second==255); b.second=std::uint8_t(rect_count); }
                }
#endif
            ++rect_count;
        };
        for(int y=0;y<=h;++y) {
            int start=-1;
            for(int x=0;x<=w;++x) {
                bool wall=x<w && (y==0 || y==h || bottom(x,y-1));
                if(wall && start<0) start=x;
                if(!wall && start>=0) { add(start,y,x,y); start=-1; }
            }
        }
        for(int x=0;x<=w;++x) {
            int start=-1;
            for(int y=0;y<=h;++y) {
                bool wall=y<h && (x==0 || x==w || left(x,y));
                if(wall && start<0) start=y;
                if(!wall && start>=0) { add(x,start,x,y); start=-1; }
            }
        }
    }
};
} // namespace tt
