#include "v4/g4_c_api.hpp"
#include "v4/g4_nn_runtime.hpp"
#include "v4/g4_vec_env.hpp"

#include <chrono>
#include <cpuid.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

namespace {
using namespace v4;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
bool bits(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

struct Obs {
    float self[2][G4_SELF_DIM], bul[2][G4_MAX_BULLETS][G4_BULLET_DIM], mask[2][G4_MAX_BULLETS];

    void extract(const PublicFrame& f, const G4MazeExt& maze, const G4SeatTracker (&history)[2], int ticks) {
        extract_g4_both(f, maze, history, ticks, self[0], bul[0][0], mask[0]);
    }
    G4Input input(int p) const { return {self[p], bul[p][0], mask[p]}; }
};

PublicFrame mirror(PublicFrame f) {
    const auto orig = f;
    const double width = f.w*f.scale;
    for (int x = 0; x < f.w; ++x)
        for (int y = 0; y < f.h; ++y) {
            const int dst = x*f.h+y, src = (f.w-1-x)*f.h+y;
            const int left = (x ? f.w-x : 0)*f.h+y;
            f.cells[dst] = (orig.cells[src] & ~2) | (orig.cells[left] & 2);
        }
    for (auto& tank : f.tanks) {
        tank.x = width-tank.x;
        tank.rotation = tt::detail::norm(-tank.rotation);
    }
    for (int k = 0; k < f.bullet_count; ++k) {
        f.bullets[k].x = width-f.bullets[k].x;
        f.bullets[k].x_speed = -f.bullets[k].x_speed;
    }
    return f;
}

using Sample = detail::FlightSample;
struct ReferencePath {
    Sample points[60];
    int length = 0, next_bounce = 30;
    int target = 0, suicide = 0, bounces = 0;
};

ReferencePath retrace(const tt::Round& walls, tt::Bullet b, int length,
                      const tt::Tank* shooter = nullptr, const tt::Tank* target = nullptr) {
    ReferencePath result{};
    result.length = std::min(length, int(b.lifetime));
    int bounces = 0;
    for (int i = 0; i < result.length; ++i) {
        tt::Events events{};
        tt::detail::fly<tt::Mode::exact>(walls, b, events);
        result.points[i] = {b.x, b.y, b.has_bounced};
        bounces += events.size;
        if (events.size && i+1 < result.next_bounce) result.next_bounce = i+1;
        if (target && target->alive && !result.target && tt::detail::in_shape(walls,*target,b.x,b.y)) {
            result.target = i+1;
            result.bounces = bounces;
        }
        if (shooter && !result.suicide && b.has_bounced && tt::detail::in_shape(walls,*shooter,b.x,b.y))
            result.suicide = i+1;
    }
    return result;
}

ReferencePath reference_shot(const tt::Round& w, const tt::Tank& src, const tt::Tank& dst,
                             int seat, int angle, int horizon) {
    if (!src.alive) return {};
    const auto dir = tt::detail::motion(tt::detail::norm(src.rotation+angle));
    const auto from = tt::Point{src.x+dir.x*w.scale*4.5/16.0, src.y+dir.y*w.scale*4.5/16.0};
    if (w.hit(from.x, from.y)) return {};
    const double scale = w.scale/50.0;
    const auto speed = [&](double d) {
        return angle ? d*4.5/7.0*scale : d*((4.5/7.0)*scale);
    };
    return retrace(w, {from.x, from.y, speed(dir.x), speed(dir.y), 0, 250, std::uint8_t(seat), false},
                   horizon, &src, &dst);
}

// The frozen engine can choose different collision-resolution branches after
// reflection. Qualify the native trajectories before testing feature symmetry.
// All frames, including those with asymmetric native paths, go through the
// independent non-mirrored feature reference below.
bool mirrored_physics(const PublicFrame& a, const PublicFrame& b,
                      const tt::Round& w, const tt::Round& flip) {
    const double width = a.w*a.scale;
    const auto same_point = [&](double x0, double y0, double x1, double y1) {
        return std::abs(x0+x1-width) < 1e-7 && std::abs(y0-y1) < 1e-7;
    };
    const auto same_flight = [&](const ReferencePath& u, const ReferencePath& v) {
        if (u.length != v.length || u.next_bounce != v.next_bounce) return false;
        for (int t = 0; t < u.length; ++t) {
            const auto& l = u.points[t];
            const auto& r = v.points[t];
            if (!same_point(l.x,l.y,r.x,r.y) || l.has_bounced != r.has_bounced) return false;
        }
        return true;
    };
    const auto start = [](const VisibleTank& v) {
        tt::Tank t{};
        t.x = v.x; t.y = v.y; t.rotation = v.rotation; t.alive = v.alive;
        return t;
    };
    const tt::Tank left[]{start(a.tanks[0]), start(a.tanks[1])};
    const tt::Tank right[]{start(b.tanks[0]), start(b.tanks[1])};
    const auto cpa_tie = [](const detail::Closest& l, const detail::Closest& r) {
        return l.frame != r.frame && std::abs(l.distance_sq - r.distance_sq) < 1e-7;
    };
    detail::Closest nearest_left[2], nearest_right[2], urgent_left[2], urgent_right[2];
    for (int k = 0; k < a.bullet_count; ++k) {
        const auto l = detail::simulation_bullet(a.bullets[k]);
        const auto r = detail::simulation_bullet(b.bullets[k]);
        if (!same_flight(retrace(w,l,60), retrace(flip,r,60))) return false;
        detail::BulletTrajectory unused;
        const auto lp = detail::predict(w,l,left,unused);
        const auto rp = detail::predict(flip,r,right,unused);
        for (int p = 0; p < 2; ++p) {
            const auto& lc = lp.closest[p];
            const auto& rc = rp.closest[p];
            if (cpa_tie(lc,rc)) return false;
            if (lc.distance_sq < nearest_left[p].distance_sq) nearest_left[p] = lc;
            if (rc.distance_sq < nearest_right[p].distance_sq) nearest_right[p] = rc;
            if (lc.more_urgent_than(urgent_left[p])) urgent_left[p] = lc;
            if (rc.more_urgent_than(urgent_right[p])) urgent_right[p] = rc;
        }
    }
    for (int p = 0; p < 2; ++p)
        if (cpa_tie(nearest_left[p],nearest_right[p]) || cpa_tie(urgent_left[p],urgent_right[p]))
            return false;

    for (int p = 0; p < 2; ++p) {
        if (!a.tanks[p].alive) continue;
        const auto& t0 = left[p];
        const auto& t1 = right[p];
        const auto path = [&](int throttle, int turn, int duration, int horizon) {
            auto l = t0, r = t1;
            for (int t = 0; t < horizon; ++t) {
                const int dir = t < duration ? turn : 0;
                l.input = action_bits(encode_action(throttle,dir,false));
                r.input = action_bits(encode_action(throttle,-dir,false));
                tt::detail::move_tank<tt::Mode::exact>(w,l);
                tt::detail::move_tank<tt::Mode::exact>(flip,r);
                if (!same_point(l.x,l.y,r.x,r.y) || std::abs(tt::detail::norm(l.rotation+r.rotation)) > 1e-7)
                    return false;
            }
            return true;
        };
        for (int throttle : {-1,0,1})
            for (int turn : {-1,0,1})
                if (!path(throttle,turn,30,turn == 0 ? 30 : 24)) return false;
        for (int turn : {-1,1})
            if (!path(1,turn,4,30) || !path(1,turn,9,30) || !path(-1,turn,4,30)) return false;
        const auto& src = left[1-p];
        const auto& dst = right[1-p];
        for (int delta = -90; delta <= 90; delta += 10) {
            const int horizon = !delta ? 60 : std::abs(delta) <= 30 ? 30 : 40;
            if (!same_flight(reference_shot(w,t0,src,p,delta,horizon),
                             reference_shot(flip,t1,dst,p,-delta,horizon))) return false;
        }
    }
    return true;
}

struct ReferenceMaze {
    const PublicFrame& frame;
    int size;

    explicit ReferenceMaze(const PublicFrame& f) : frame(f), size(f.w*f.h) {}

    std::array<int,4> edges(int cell) const {
        const auto& f = frame;
        const int x = cell/f.h, y = cell%f.h;
        return {x && !(f.cells[cell]&2) ? cell-f.h : -1,
                x+1 < f.w && !(f.cells[cell+f.h]&2) ? cell+f.h : -1,
                y && !(f.cells[cell-1]&1) ? cell-1 : -1,
                y+1 < f.h && !(f.cells[cell]&1) ? cell+1 : -1};
    }

    auto bfs(int source, int a = -1, int b = -1) const {
        std::array<int,120> dist;
        dist.fill(-1);
        int queue[120]{source}, tail = 1;
        dist[source] = 0;
        for (int head = 0; head < tail; ++head)
            for (int u : edges(queue[head])) {
                if (u < 0 || dist[u] >= 0 || (queue[head] == a && u == b) ||
                    (queue[head] == b && u == a)) continue;
                dist[u] = dist[queue[head]]+1;
                queue[tail++] = u;
            }
        return dist;
    }
};

int test_topology(const PublicFrame& f, const G4MazeExt& maze, const Obs& obs, int seat) {
    const ReferenceMaze ref(f);
    const auto& own = f.tanks[seat];
    const auto& opp = f.tanks[1-seat];
    const int a = maze.cell(own.x, own.y), b = maze.cell(opp.x, opp.y);
    const auto d0 = ref.bfs(a), d1 = ref.bfs(b);
    int own_count = 0, opp_count = 0, exits = 0, first = -1;
    for (int c = 0; c < ref.size; ++c) {
        own_count += d0[c] >= 0 && d0[c] < d1[c];
        opp_count += d1[c] >= 0 && d1[c] < d0[c];
    }
    const auto ratio = [&](int n) { return float(n/double(std::max(1, f.reachable_count))); };
    require(obs.self[seat][43] == ratio(own_count) && obs.self[seat][44] == ratio(opp_count), "Voronoi");
    for (int c : ref.edges(a))
        if (c >= 0 && d0[b] > 0 && d1[c] == d0[b]-1) {
            ++exits;
            first = c;
        }
    int alt = exits == 1 ? ref.bfs(a, a, first)[b] : d0[b];
    require(obs.self[seat][45] == float(exits == 1 && alt < 0), "Tarjan bridge");
    const float detour = exits != 1 ? 0.0f : alt < 0 ? 1.0f : std::min(1.0f, (alt-d0[b])/12.0f);
    require(obs.self[seat][46] == detour, "alternate flank detour");
    int cover = 0;
    tt::Point direction{};
    const auto& walls = maze.geometry();
    if (own.alive && opp.alive)
        for (int c : ref.edges(a)) {
            if (c < 0) continue;
            const auto from = maze.center(c);
            const tt::Point d{opp.x-from.x, opp.y-from.y};
            const double length = std::hypot(d.x, d.y);
            double hit = NO_WALL;
            if (!length) hit = walls.hit(from.x, from.y) ? 0 : NO_WALL;
            else {
                const Ray ray(from, {d.x/length, d.y/length});
                for (int i = 0; i < walls.rect_count; ++i)
                    hit = std::min(hit, ray.entry(walls.rects[i], length));
            }
            if (hit != NO_WALL) {
                ++cover;
                direction.x += (c/f.h)-(a/f.h);
                direction.y += (c%f.h)-(a%f.h);
            }
        }
    if (cover) {
        direction.x /= cover;
        direction.y /= cover;
    }
    const auto ego = Ego(own.rotation).project(direction);
    require(obs.self[seat][47] == float(cover > 0) &&
            obs.self[seat][48] == float(ego.x) && obs.self[seat][49] == float(ego.y), "one-step cover");
    return d0[b];
}

void test_ballistics(const PublicFrame& f, const G4MazeExt& maze, const G4SeatTracker (&track)[2],
                     const Obs& obs) {
    const auto& w = maze.geometry();
    tt::Tank t[2]{};
    for (int p = 0; p < 2; ++p) {
        const auto& a = f.tanks[p];
        t[p].x = a.x; t[p].y = a.y; t[p].rotation = a.rotation; t[p].alive = a.alive;
    }
    const bool close = std::hypot(t[0].x-t[1].x,t[0].y-t[1].y) < 4*f.scale;
    ReferencePath live[G4_MAX_BULLETS], shots[2][7];
    for (int p = 0; p < 2; ++p)
        for (int i = 0; i < 7; ++i)
            shots[p][i] = reference_shot(w,t[p],t[1-p],p,10*(i-3),30);
    for (int i = 0; i < f.bullet_count; ++i) {
        const auto b = detail::simulation_bullet(f.bullets[i]);
        live[i] = retrace(w, b, 30);
        detail::BulletTrajectory unused;
        const auto cpa = detail::predict(w, b, t, unused);
        for (int p = 0; p < 2; ++p) {
            const auto* feat = obs.bul[p][i];
            require(feat[26] == live[i].next_bounce/30.0f, "next bounce");
            for (int j = 0; j < 2; ++j) {
                const auto& c = cpa.closest[p^j];
                require(feat[9+3*j] == c.time_feature() && feat[10+3*j] == c.distance_feature(f.scale) &&
                        feat[11+3*j] == float(c.hit), "live CPA");
            }
            require(feat[15] == cpa.bounces_before_hit/3.0f, "bounces before first hit");
        }
    }
    const auto survives = [&](int p, int horizon, int first, int later, int duration,
                              bool scan_live, int extra, bool threat) {
        auto tank = t[p];
        if (!tank.alive) return horizon;
        for (int i = 0; i < horizon; ++i) {
            tank.input = action_bits(i < duration ? first : later);
            tt::detail::move_tank<tt::Mode::exact>(w, tank);
            const auto hit = [&](const ReferencePath& path, int tick, bool self) {
                if (tick < 0 || tick >= path.length) return false;
                const auto& q = path.points[tick];
                return (!self || q.has_bounced) && tt::detail::in_shape(w, tank, q.x, q.y);
            };
            if (scan_live)
                for (int b = 0; b < f.bullet_count; ++b)
                    if (hit(live[b], i, f.bullets[b].owner == p)) return i;
            if (extra >= 0 && hit(shots[extra][3], i, extra == p)) return i;
            if (threat)
                for (int k = 0; k < 7; ++k)
                    if (hit(shots[1-p][k], i-std::abs(k-3), false)) return i;
        }
        return horizon;
    };
    const auto can_fire = [&](int p) {
        return t[p].alive && track[p].own_latch_known && track[p].own_trigger_released &&
               f.tanks[p].bullets_fired < 5;
    };
    for (int p = 0; p < 2; ++p) {
        const int e = 1-p, bfs = test_topology(f, maze, obs, p);
        const auto* feature = obs.self[p];
        for (int own : {1, 0}) {
            const int shooter = own ? p : e;
            for (int side = 0; side < 2; ++side) {
                int best_angle = 0, best = 50, bounces = 0;
                if (close && 0 <= bfs && bfs <= 5)
                    for (int a = 90; a >= 40; a -= 10) {
                        const int angle = side ? a : -a;
                        const auto s = reference_shot(w,t[shooter],t[1-shooter],shooter,angle,40);
                        if (s.target && (!own || !s.suicide) && a/10+s.target <= best) {
                            best = a/10+s.target; best_angle = angle; bounces = s.bounces;
                        }
                    }
                const auto* out = feature + (own ? 176+5*side : 186+4*side);
                require(out[0] == float(best_angle != 0) &&
                        out[1] == float(std::sin(best_angle*tt::deg)) &&
                        out[2] == (best_angle ? float(std::cos(best_angle*tt::deg)) : 0.0f) &&
                        out[3] == best/50.0f && (!own || out[4] == std::min(bounces,3)/3.0f),
                        "wide bank-shot summary");
            }
        }
        int kills = 0, best_survival = 0, mobility = 0;
        float best_trap = 0;
        for (int m = 0; m < 9; ++m) {
            const int own = survives(p,18,2*m,2*m,0,true,-1,false);
            const int opp = survives(e,18,2*m,2*m,0,true,-1,false);
            const int trap = close ? survives(p,24,2*m,2*m,0,true,can_fire(p)?p:-1,false) : 24;
            const int threat = close && t[e].alive && f.tanks[e].bullets_fired < 5 ?
                survives(p,18,2*m,2*m,0,false,-1,true) : 18;
            require(feature[194+m] == own/18.0f && feature[229+m] == opp/18.0f &&
                    feature[220+m] == trap/24.0f && feature[211+m] == threat/18.0f, "move 9 probes");
            mobility += opp == 18;
            if (close && t[e].alive && can_fire(p)) {
                const int checkmate = survives(e,18,2*m,2*m,0,true,p,false);
                kills += checkmate < 18;
                best_survival = std::max(best_survival, checkmate);
                best_trap = std::max(best_trap, trap/24.0f);
            } else {
                best_survival = 18;
                best_trap = 1.0f;
            }
        }
        require(feature[238] == kills/9.0f && feature[239] == best_survival/18.0f &&
                feature[240] == best_trap && feature[241] == mobility/9.0f, "checkmate and mobility");
        constexpr int throttle[]{1,-1,1,1,1,1,-1,-1};
        constexpr int turn[]{0,0,-1,1,-1,1,-1,1};
        constexpr int duration[]{0,0,4,4,9,9,4,4};
        for (int i = 0; i < 8; ++i) {
            const int first = encode_action(throttle[i],turn[i],false);
            const int later = encode_action(throttle[i],0,false);
            const int count = survives(p,30,first,later,duration[i],true,-1,false);
            require(feature[203+i] == count/30.0f, "arc dodge");
        }
    }
}

void test_features() {
    std::int32_t constants[12]{};
    constexpr std::int32_t expected[]{4,272,10,28,96,4,18,512,2,2,2,3};
    v4_g4_get_constants(constants);
    require(bits(constants, expected), "C ABI constants");
    float maximum = 0;
    int tested = 0, native_asymmetry = 0, token_count = 0, close_count = 0;
    for (std::uint32_t seed = 21; tested < 200; ++seed) {
        tt::Simulator sim;
        tt::Events events;
        auto state = sim.initial(seed, events);
        auto f = snapshot(sim.round(state), state, 750);
        // Rescale only arenas whose outer walls fit the simulator's fixed bins.
        if (50.0*f.h + 3.0 >= tt::Round::ny*tt::Round::bin_size-tt::Round::padding) continue;
        for (auto& t : state.tanks) { t.x *= 50.0/f.scale; t.y *= 50.0/f.scale; }
        f.scale = 50.0;
        f.half = 3.0;
        f.display_scale = 0.275;
        G4MazeExt maze, reflected;
        maze.rebuild(f);
        auto walls = maze.geometry();
        walls.key = state.round_key;
        sim.bind(&walls);
        // Use legal close-start cells for half of the rounds.
        if (seed%2) {
            const int src = maze.cell(state.tanks[0].x,state.tanks[0].y);
            for (int c = 0; c < f.w*f.h; ++c)
                if (maze.bfs_dist[src][c] == 2) {
                    const auto center = maze.center(c);
                    state.tanks[1].x = center.x;
                    state.tanks[1].y = center.y;
                    break;
                }
        }
        // An actual turn enters the 10-degree action lattice. Spawn headings at
        // its half-steps use the simulator's asymmetric tie-break toward +10.
        tt::set_inputs(state, tt::turn_left, tt::turn_right);
        sim.step(state,events);
        f = snapshot(walls,state,750);
        auto reflected_frame = mirror(f);
        reflected.rebuild(reflected_frame);
        G4SeatTracker a[2], b[2];
        for (int p = 0; p < 2; ++p) {
            a[p].reset(f,0.2f,p == 0 || seed%3);
            b[p].reset(reflected_frame,0.2f,p == 0 || seed%3);
        }
        for (int tick = 0; tick < 35 && tested < 200 && !state.frozen; ++tick) {
            Obs x, y;
            x.extract(f, maze, a, tick);
            test_ballistics(f,maze,a,x);
            const bool comparable = mirrored_physics(f,reflected_frame,maze.geometry(),reflected.geometry());
            if (comparable) y.extract(reflected_frame, reflected, b, tick);
            const auto check = [&](float got, float want, int p, int k, int i) {
                const float err = std::abs(got-want);
                maximum = std::max(maximum, err);
                if (!std::isfinite(got) || err > 1e-5f) {
                    std::cerr << "Mirror seed " << seed << " tick " << tick << " seat " << p
                              << " token " << k << " channel " << i << " got " << got << " expected " << want << '\n';
                    throw std::runtime_error("geometric mirror");
                }
            };
            for (int p = 0; p < 2; ++p) {
                float self[G4_SELF_DIM], bul[G4_MAX_BULLETS][G4_BULLET_DIM], mask[G4_MAX_BULLETS];
                extract_g4_features(f,maze,a[p],p,tick,self,bul[0],mask);
                require(bits(self,x.self[p]) && bits(bul,x.bul[p]) && bits(mask,x.mask[p]), "single/both feature parity");
                if (!comparable) continue;
                for (int i = 0; i < G4_SELF_DIM; ++i)
                    check(y.self[p][i], G4_SIGN_SELF[i]*x.self[p][G4_PERM_SELF[i]], p,-1,i);
                require(bits(x.mask[p],y.mask[p]), "mirror mask");
                for (int k = 0; k < G4_MAX_BULLETS; ++k)
                    for (int i = 0; i < G4_BULLET_DIM; ++i)
                        check(y.bul[p][k][i], G4_SIGN_BUL[i]*x.bul[p][k][i], p,k,i);
            }

            auto hidden = state;
            hidden.rng.state ^= 0xcafef00d;
            hidden.tanks[1].trigger_released = !hidden.tanks[1].trigger_released;
            hidden.tanks[1].input ^= 31;
            hidden.round_shots_fired[1] += 15;
            hidden.tank_fields[1][0] = -23;
            hidden.crate_timer += 8;
            if (hidden.bullet_count < 10) hidden.bullets[hidden.bullet_count].lifetime = 199;
            const auto same_public = snapshot(walls,hidden,750);
            Obs isolated;
            isolated.extract(same_public,maze,a,tick);
            require(bits(x,isolated), "public isolation");

            if (comparable) {
                ++tested;
                token_count += f.bullet_count;
                close_count += std::hypot(f.tanks[0].x-f.tanks[1].x, f.tanks[0].y-f.tanks[1].y) < 200;
            } else {
                ++native_asymmetry;
                require(native_asymmetry < 1000, "insufficient mirror-compatible gameplay");
            }
            const int actions[]{encode_action(tick%10 < 5 ? 1 : -1,tick%9 < 4 ? -1 : 0,tick%4 == 0),
                                encode_action(tick%11 < 5 ? -1 : 1,tick%8 < 3 ? 1 : 0,tick%3 == 0)};
            tt::set_inputs(state,action_bits(actions[0]),action_bits(actions[1]));
            sim.step(state,events);
            const auto after = snapshot(walls,state,750), after_m = mirror(after);
            for (int p = 0; p < 2; ++p) {
                const bool deliver = p == 0 || seed%3;
                a[p].observe(f,after,p,deliver?actions[p]:-1);
                b[p].observe(reflected_frame,after_m,p,deliver?G4_PERM_ACT[actions[p]]:-1);
            }
            f = after;
            reflected_frame = after_m;
        }
    }
    require(token_count > 0 && close_count > 0, "feature fixture coverage");
    std::cout << "PASS schema, mirror (200 frames, " << close_count << " close, " << token_count
              << " live tokens, max error " << maximum << "), public isolation, naive ballistics and topology\n"
              << native_asymmetry << " extra frames had native contact or CPA ties and ran the non-mirrored checks\n";
}

struct Scratch {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("g4-m0-" + std::to_string(Clock::now().time_since_epoch().count()));
    std::filesystem::path net = directory / "net.v4net";
    std::filesystem::path q = directory / "head.v4qmat";
    Scratch() { require(std::filesystem::create_directory(directory), "create test scratch"); }
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove(net, ec);
        std::filesystem::remove(q, ec);
        std::filesystem::remove(directory, ec);
    }
};

template<std::size_t N>
void save(const std::filesystem::path& path, const char* magic, const std::array<std::int32_t,N>& header,
          const std::vector<float>& weights) {
    std::ofstream out(path,std::ios::binary);
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(header.data()), N*4);
    out.write(reinterpret_cast<const char*>(weights.data()), weights.size()*4);
    out.close();
    require(bool(out), "write model fixture");
}

std::vector<float> random_net(int h, int act, const std::filesystem::path& path) {
    const int stem = h == 512 ? 2 : 3, heads = h == 512 ? 2 : 0;
    std::mt19937 rng(181+h+act);
    std::vector<float> weights;
    const auto add = [&](int n, float amplitude, float center = 0) {
        for (int i = 0; i < n; ++i)
            weights.push_back(center + amplitude*(float(int(rng()%65537)-32768)/32768.0f));
    };
    const auto layer = [&](int n, int m, float gain = 0.7f) {
        add(n*m, gain/std::sqrt(float(m)));
        add(n, 0.13f);
    };
    add(272,0.04f);
    add(272,0.1f,1.0f);
    layer(96,28); layer(96,96); layer(96,272); layer(96,96); layer(96,96);
    add(96,0.23f);
    layer(h,464);
    add(h,0.1f,1.0f);
    for (int i = 0; i < stem+2*heads; ++i) {
        layer(h,h,0.9f);
        add(h,0.8f,0.5f); // Includes negative s1, exercising weight and bias folding.
        layer(h,h,0.8f);
        add(h,0.6f,0.5f); // Exercises both alpha clamps.
    }
    layer(18,h); layer(3,h); layer(1,h);
    require(weights.size() == (h == 512 ? 3465462 : 578806), "fixture weight count");
    const std::array<std::int32_t,16> header{4,272,10,28,96,4,18,h,stem,heads,heads,3,act,128,0,0};
    save(path,"V4NET004",header,weights);
    return weights;
}

struct ScalarNet {
    using Floats = std::vector<float>;
    const float* weights;
    int h, act, stem, tower;

    Floats linear(const float*& cursor, std::span<const float> x, int n) const {
        Floats y(n);
        const auto* bias = cursor+n*x.size();
        for (int r = 0; r < n; ++r) {
            double sum = 0;
            for (auto f : x) sum += double(f)* *cursor++;
            y[r] = float(sum) + bias[r];
        }
        cursor += n;
        return y;
    }

    void activate(Floats& x) const {
        for (auto& v : x) {
            if (act == 0) {
                const auto c = std::clamp(v,0.0f,1.0f);
                v = c*c;
            } else {
                v = std::clamp(v/(1.0f+std::exp(-v)),-0.28f,4.0f);
            }
        }
    }

    void normalize(Floats& x) const {
        double power = 0;
        for (auto v : x) power += double(v)*v;
        const auto scale = 1.0f/std::sqrt(float(power/x.size()) + 1e-6f);
        for (auto& v : x) v *= scale;
    }

    void block(const float*& w, Floats& x) const {
        auto a = linear(w,x,h);
        for (auto& v : a) v *= *w++;
        activate(a);
        auto d = linear(w,a,h);
        normalize(d);
        for (int i = 0; i < h; ++i) x[i] += std::clamp(*w++,0.01f,0.99f)*(d[i]-x[i]);
        normalize(x);
    }

    Floats run(G4Input input, G4Output& out) const {
        constexpr int K = 96;
        Floats joined(464);
        const float* mean = weights;
        const float* inv_std = mean+272;
        for (int i = 0; i < 272; ++i) joined[i] = (input.self[i]-mean[i])*inv_std[i];
        const float* fc1 = inv_std+272;
        const float* fc2 = fc1+K*(28+1);
        const float* qb = fc2+K*(K+1);
        const float* kb = qb+K*(272+1);
        const float* vb = kb+K*(K+1);
        const float* sink = vb+K*(K+1);
        const float* w = qb;
        auto query = linear(w,std::span(joined).first(272),K);
        std::vector<Floats> keys, values;
        for (int b = 0; b < 10; ++b) {
            if (input.mask[b] <= 0.5f) continue;
            w = fc1;
            auto a = linear(w,{input.bullets+28*b,28},K);
            require(w == fc2, "scalar stream fc2");
            activate(a);
            a = linear(w,a,K);
            activate(a);
            for (int i = 0; i < K; ++i)
                joined[272+K+i] = keys.empty() ? a[i] : std::max(joined[272+K+i],a[i]);
            w = kb;
            keys.push_back(linear(w,a,K));
            values.push_back(linear(w,a,K));
        }
        for (int i = 0; i < K; i += 24) {
            const auto score = [&](const float* key) {
                double d = 0;
                for (int j = i; j < i+24; ++j) d += double(query[j])*key[j];
                return std::exp(d/std::sqrt(24.0));
            };
            std::vector<double> mass;
            double total = score(sink);
            for (const auto& key : keys) {
                mass.push_back(score(key.data()));
                total += mass.back();
            }
            for (int j = i; j < i+24; ++j) {
                double sum = 0;
                for (std::size_t b = 0; b < values.size(); ++b) sum += mass[b]*values[b][j];
                joined[272+j] = float(sum/total);
            }
        }
        w = sink+K;
        auto x = linear(w,joined,h);
        for (auto& v : x) v *= *w++;
        normalize(x);
        for (int i = 0; i < stem; ++i) block(w,x);
        auto pol = x;
        for (int i = 0; i < tower; ++i) block(w,pol);
        for (int i = 0; i < tower; ++i) block(w,x);
        const auto logits = linear(w,pol,18), wdl = linear(w,x,3), legacy = linear(w,x,1);
        std::copy_n(logits.data(),18,out.logits);
        std::copy_n(wdl.data(),3,out.wdl);
        out.legacy = legacy[0];
        return x;
    }
};

Obs random_input(std::mt19937& rng, int example) {
    Obs obs{};
    const auto next = [&] { return float(int(rng()%65537)-32768)/32768.0f; };
    for (int p = 0; p < 2; ++p) {
        for (auto& x : obs.self[p]) x = next();
        for (int k = 0; k < 10; ++k) {
            const bool active = example%3 == 2 || (example%3 == 1 && (k+p)%3 == 0);
            obs.mask[p][k] = active ? 1.0f : 0.5f;
            for (auto& x : obs.bul[p][k]) x = active ? next() : std::numeric_limits<float>::quiet_NaN();
        }
    }
    return obs;
}

void test_network(const Scratch& files) {
    require(g4_detail::verify_integer_dots(), "integer dots and group correction");
    std::cout << "PASS W8A8 scalar and AVX2" << (G4Net::has_avxvnni() ? " and AVX-VNNI" : " (AVX-VNNI unavailable)")
              << " integer dots\n";
    for (int h : {256,512})
        for (int act : {0,1}) {
            const auto weights = random_net(h,act,files.net);
            const auto fp = G4Net::load(files.net,G4Quant::fp32);
            const auto i8 = G4Net::load(files.net,G4Quant::int8);
            require(fp && i8 && fp->hidden_dim() == h && i8->hidden_dim() == h, "load V4NET004");
            const ScalarNet scalar{weights.data(),h,act,h == 512 ? 2 : 3,h == 512 ? 2 : 0};
            std::mt19937 rng(398);
            float max_error = 0;
            double abs_error = 0;
            int agreement = 0, observations = 0;
            for (int i = 0; i < 24; ++i) {
                const auto obs = random_input(rng,i);
                const G4Input in[]{obs.input(0),obs.input(1)};
                float fp_emb[2][512], int_emb[2][512];
                G4Output f[2], q[2];
                fp->forward_both_full(in,f,fp_emb[0],fp_emb[1]);
                i8->forward_both_full(in,q,int_emb[0],int_emb[1]);
                const auto close = [&](float a, float b) {
                    require(std::isfinite(a) && std::isfinite(b), "nonfinite network");
                    max_error = std::max(max_error,std::abs(a-b));
                };
                for (int p = 0; p < 2; ++p) {
                    G4Output r;
                    const auto emb = scalar.run(in[p],r);
                    for (int j = 0; j < h; ++j) close(fp_emb[p][j],emb[j]);
                    for (int j = 0; j < 18; ++j) {
                        close(f[p].logits[j],r.logits[j]);
                        abs_error += std::abs(f[p].logits[j]-q[p].logits[j]);
                    }
                    for (int j = 0; j < 3; ++j) close(f[p].wdl[j],r.wdl[j]);
                    close(f[p].legacy,r.legacy);
                    agreement += std::max_element(f[p].logits,f[p].logits+18)-f[p].logits ==
                        std::max_element(q[p].logits,q[p].logits+18)-q[p].logits;
                    ++observations;
                }
                for (auto* model : {fp.get(),i8.get()}) {
                    const auto& ref = model == fp.get() ? f : q;
                    const auto& ref_emb = model == fp.get() ? fp_emb : int_emb;
                    G4Output pol[2]{}, val[2]{};
                    float embeddings[2][512];
                    model->forward_both_policy_only(in,pol);
                    model->forward_both_value_only(in,val,embeddings[0],embeddings[1]);
                    for (int p = 0; p < 2; ++p) {
                        require(bits(pol[p].logits,ref[p].logits) && bits(val[p].wdl,ref[p].wdl) &&
                                bits(val[p].legacy,ref[p].legacy) &&
                                std::memcmp(embeddings[p],ref_emb[p],h*sizeof(float)) == 0, "selective both heads");
                        G4Output single{}, split{};
                        float single_emb[512], split_emb[512];
                        model->forward_full(in[p],single,single_emb);
                        model->forward_policy_only(in[p],split);
                        model->forward_value_only(in[p],split,split_emb);
                        require(bits(single,split) && std::memcmp(single_emb,split_emb,h*sizeof(float)) == 0,
                                "selective single heads");
                        require(bits(single,ref[p]) && std::memcmp(single_emb,ref_emb[p],h*sizeof(float)) == 0,
                                "single/both network parity");
                    }
                }
            }
            const auto mae = abs_error/(observations*18);
            std::cout << "H=" << h << " act=" << act << " FP32 max error " << max_error
                      << ", INT8 logit MAE " << mae << ", top-1 " << agreement << '/' << observations << '\n';
            require(max_error < 1e-5f, "V4NET004 scalar forward");
            require(mae < 0.025 && agreement >= observations*0.80, "synthetic INT8 accuracy");

            const auto path = files.net.u8string();
            const auto handle = v4_g4_net_load(reinterpret_cast<const char*>(path.c_str()),0);
            require(handle != nullptr, "C ABI network load");
            const auto obs = random_input(rng,1);
            float logits[2][18], wdl[2][3], legacy[2], emb[1024], reference[2][512];
            v4_g4_net_forward_batch(handle,2,obs.self[0],obs.bul[0][0],obs.mask[0],logits[0],wdl[0],legacy,emb);
            v4_g4_net_free(handle);
            G4Output output[2];
            const G4Input in[]{obs.input(0),obs.input(1)};
            fp->forward_both_full(in,output,reference[0],reference[1]);
            for (int p = 0; p < 2; ++p)
                require(bits(output[p].logits,logits[p]) && bits(output[p].wdl,wdl[p]) &&
                        bits(output[p].legacy,legacy[p]) && std::memcmp(reference[p],emb+p*h,h*sizeof(float)) == 0,
                        "network C ABI batch");
            std::ofstream(files.net,std::ios::app|std::ios::binary).put(1);
            require(!G4Net::load(files.net), "reject trailing network bytes");
        }
    std::cout << "PASS V4NET004 scalar parity, synthetic INT8 accuracy, selective inference and C ABI\n";
}

void random_qhead(const std::filesystem::path& path, int h) {
    std::vector<float> weights(2*(18*16+18)*(h+1));
    std::mt19937 rng(16264);
    for (auto& v : weights) v = float(int(rng()%1025)-512)*0.000052f;
    save(path,"V4QMAT02",std::array<std::int32_t,4>{h,18,16,0},weights);
}

void test_qhead(const Scratch& files) {
    for (int h : {256,512}) {
        random_qhead(files.q,h);
        const auto head = G4QHead::load(files.q);
        require(head && head->hidden_dim() == h, "load V4QMAT02");
        std::mt19937 rng(10917);
        float max_error = 0;
        for (int sample = 0; sample < 16; ++sample) {
            float a[512], b[512], q[18][18], swap[18][18];
            for (auto* x : {a,b})
                for (int j = 0; j < h; ++j) x[j] = float(int(rng()%8193)-4096)/4096;
            head->evaluate(a,b,q);
            head->evaluate(b,a,swap);
            bool nonzero = false;
            for (int i = 0; i < 18; ++i)
                for (int j = 0; j < 18; ++j) {
                    require(std::isfinite(q[i][j]) && std::abs(q[i][j]) <= 1, "Q bounds");
                    max_error = std::max(max_error,std::abs(q[i][j]+swap[j][i]));
                    nonzero |= q[i][j] != 0.0f;
                }
            require(nonzero, "nontrivial Q");
        }
        require(max_error == 0.0f, "Q anti-symmetry");
    }
    std::cout << "PASS V4QMAT02 anti-symmetry at both widths, max swap error 0\n";
}

template<class T>
bool same_slice(const std::vector<T>& slice, const std::vector<T>& full, int begin, int stride) {
    return std::memcmp(slice.data(), full.data()+begin*stride, slice.size()*sizeof(T)) == 0;
}

struct Batch {
    std::vector<float> self, bul, mask, poses, old_self, old_bul, old_mask, rewards;
    std::vector<std::uint8_t> natural, dones, truncs, died;
    std::vector<std::int32_t> winners;
    explicit Batch(int n)
        : self(n*2*G4_SELF_DIM), bul(n*2*G4_MAX_BULLETS*G4_BULLET_DIM), mask(n*2*G4_MAX_BULLETS),
          poses(n*8), old_self(n*2*V3_SELF_DIM), old_bul(n*2*V3_MAX_BULLETS*V3_BULLET_DIM),
          old_mask(n*2*V3_MAX_BULLETS), rewards(n*2), natural(n), dones(n), truncs(n), died(n*2),
          winners(n) {}

    G4Observations obs(bool compat) {
        return {self.data(), bul.data(), mask.data(), natural.data(), poses.data(),
                compat ? old_self.data() : nullptr, compat ? old_bul.data() : nullptr,
                compat ? old_mask.data() : nullptr};
    }
    V3Observations v3() { return {old_self.data(),old_bul.data(),old_mask.data(),natural.data()}; }
    V3Outcomes result() { return {rewards.data(),dones.data(),truncs.data(),winners.data(),died.data()}; }

    void matches(const Batch& full, int begin, bool compat) const {
        require(same_slice(self,full.self,begin,2*G4_SELF_DIM) &&
                same_slice(bul,full.bul,begin,2*G4_MAX_BULLETS*G4_BULLET_DIM) &&
                same_slice(mask,full.mask,begin,2*G4_MAX_BULLETS) &&
                same_slice(poses,full.poses,begin,8) && same_slice(natural,full.natural,begin,1),
                "slice-relative observations and poses");
        require(same_slice(rewards,full.rewards,begin,2) && same_slice(died,full.died,begin,2) &&
                same_slice(dones,full.dones,begin,1) && same_slice(truncs,full.truncs,begin,1) &&
                same_slice(winners,full.winners,begin,1), "slice-relative outcomes");
        if (compat)
            require(same_slice(old_self,full.old_self,begin,2*V3_SELF_DIM) &&
                    same_slice(old_bul,full.old_bul,begin,2*V3_MAX_BULLETS*V3_BULLET_DIM) &&
                    same_slice(old_mask,full.old_mask,begin,2*V3_MAX_BULLETS), "slice-relative V3");
    }

    void finite() const {
        for (const auto* v : {&self, &bul, &mask, &poses, &rewards})
            require(std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }),
                    "nonfinite pool output");
    }
};

void test_pool() {
    constexpr std::uint64_t seed = 0x37f3bd42ab581ec1ULL;
    constexpr int count = 13, split = 5, cap = 31;
    G4VecEnv full(count,3,cap,seed);
    V3VecEnv ref(count,3,cap,seed);
    std::unique_ptr<void,decltype(&v4_g4_pool_destroy)>
        sliced(v4_g4_pool_create(count,4,cap,seed),v4_g4_pool_destroy);
    require(bool(sliced), "create C ABI pool");
    Batch both(count), a(split), b(count-split), legacy(count), reset(count);
    full.reset_all(seed,both.obs(true));
    ref.reset_all(seed,legacy.v3());
    const auto ro = reset.obs(true);
    v4_g4_pool_reset_all(sliced.get(),seed,ro.self,ro.bullets,ro.mask,ro.natural,ro.poses,
                         ro.v3_self,ro.v3_bul,ro.v3_mask);
    reset.matches(both,0,true);
    const auto legacy_matches = [&] {
        require(both.old_self == legacy.old_self && both.old_bul == legacy.old_bul && both.old_mask == legacy.old_mask,
                "bit-exact Schema V3 legacy pool parity");
        require(std::memcmp(both.old_self.data(),legacy.old_self.data(),both.old_self.size()*sizeof(float)) == 0 &&
                std::memcmp(both.old_bul.data(),legacy.old_bul.data(),both.old_bul.size()*sizeof(float)) == 0,
                "bit-exact Schema V3 payload");
    };
    legacy_matches();
    for (int i = 0; i < count*2; ++i) require(both.poses[4*i+3] == 0.0f, "reset fired mask");
    std::int32_t scripted[count], scripted_ref[count];
    v4_g4_pool_scripted_actions_range(sliced.get(),1,2,split,count,scripted);
    ref.scripted_actions(1,2,scripted_ref);
    require(std::equal(scripted,scripted+count-split,scripted_ref+split), "scripted range");

    G4Round pose_reference;
    tt::Events events;
    auto rng_seed = seed;
    const auto seed0 = next_random(rng_seed);
    auto seed_stream = seed0;
    pose_reference.begin(std::uint32_t(next_random(seed_stream)),cap,0);
    std::mt19937 random(183);
    std::int32_t actions[2*count];
    int terminations = 0;
    for (int tick = 0; tick < 100; ++tick) {
        for (auto& action : actions) action = int(random()%18);
        if (tick == 0) actions[0] = actions[1] = encode_action(0,0,true);
        const bool compat = tick < 26 || tick >= 52;
        full.step(actions,both.obs(compat),both.result());
        ref.step(actions,legacy.v3(),legacy.result());
        if (compat) legacy_matches();
        const auto run = [&](Batch& bank, int start, int end) {
            const auto o = bank.obs(compat);
            const auto r = bank.result();
            v4_g4_pool_step_range_async(sliced.get(),start,end,actions+2*start,
                o.self,o.bullets,o.mask,r.rewards,r.dones,r.truncs,r.winners,o.natural,r.died,
                o.poses,o.v3_self,o.v3_bul,o.v3_mask);
            v4_g4_pool_wait(sliced.get());
            bank.matches(both,start,compat);
        };
        run(b,split,count);
        run(a,0,split);
        terminations += std::count(both.dones.begin(),both.dones.end(),1);

        const auto step = pose_reference.step(actions[0],actions[1],events);
        bool fired[2]{};
        for (const auto& event : events) if (event.kind == tt::Kind::fire) fired[event.actor] = true;
        if (step.result.done) pose_reference.begin(std::uint32_t(next_random(seed_stream)),cap,0);
        for (int p = 0; p < 2; ++p) {
            const auto& t = pose_reference.frame.tanks[p];
            const float pose[] = {float(t.x/pose_reference.frame.scale),float(t.y/pose_reference.frame.scale),
                                  float(t.rotation),float(fired[p])};
            require(std::memcmp(pose,both.poses.data()+4*p,sizeof(pose)) == 0, "actual step pose and fire event");
        }
    }
    require(terminations > 0, "auto-reset coverage");

    G4VecEnv soak(64,8,750,seed);
    Batch out(64);
    std::int32_t input[128];
    // Fill worker-local rings from natural play, then exercise snapshot/synth resets.
    for (int t = 0; t < 1000; ++t) {
        if (t == 350) soak.set_curriculum(0.45f,0.25f,0.5f,0.3f);
        for (auto& action : input) action = int(random()%18);
        soak.step_range_async(0,64,input,out.obs(false),out.result());
        soak.wait();
        out.finite();
    }
    std::cout << "PASS async split banks, C ABI, exact V3 toggle parity, poses, and 1,000 x 64 soak\n";
}

class Pin {
#ifdef _WIN32
    DWORD_PTR previous_ = 0;
    int previous_priority_ = THREAD_PRIORITY_ERROR_RETURN;
#else
    cpu_set_t previous_{};
#endif
    bool pinned_ = false;
public:
    explicit Pin(int cpu) {
#ifdef _WIN32
        if (cpu >= 0 && cpu < int(sizeof(DWORD_PTR)*8))
            previous_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
        pinned_ = previous_ != 0;
        if (pinned_) {
            previous_priority_ = GetThreadPriority(GetCurrentThread());
            if (previous_priority_ != THREAD_PRIORITY_ERROR_RETURN)
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
#else
        if (cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0,sizeof(previous_),&previous_) != 0) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu,&set);
        pinned_ = sched_setaffinity(0,sizeof(set),&set) == 0;
#endif
    }
    bool pinned() const { return pinned_; }
    ~Pin() {
        if (!pinned_) return;
#ifdef _WIN32
        if (previous_priority_ != THREAD_PRIORITY_ERROR_RETURN)
            SetThreadPriority(GetCurrentThread(),previous_priority_);
        SetThreadAffinityMask(GetCurrentThread(),previous_);
#else
        sched_setaffinity(0,sizeof(previous_),&previous_);
#endif
    }
};

template<class F>
double latency(const char* label, F run) {
    constexpr int trials = 1024;
    for (int i = 0; i < 128; ++i) run(i);
    std::array<double,trials> times;
    for (int i = 0; i < trials; ++i) {
        const auto start = Clock::now();
        run(i);
        times[i] = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
    std::sort(times.begin(),times.end());
    std::cout << std::fixed << std::setprecision(2) << label << " P50 " << times[trials/2]
              << " us, P95 " << times[trials*95/100] << " us\n";
    return times[trials/2];
}

struct BenchFeatures {
    G4Round round;
    PublicFrame f;

    BenchFeatures() {
        round.begin(275,750,0);
        std::uint64_t rng = 519;
        g4_close_synth(round,rng);
        f = round.frame;
    }

    void bullets(int count) {
        f.bullet_count = count;
        for (int p = 0; p < 2; ++p) f.tanks[p].bullets_fired = 0;
        for (int k = 0; k < count; ++k) {
            const int owner = k%2;
            const auto& tank = f.tanks[owner];
            const auto d = tt::detail::motion(tt::detail::norm(tank.rotation+30.0*(k-4)));
            const double s = f.scale, speed = (4.5/7.0)*(s/50.0);
            f.bullets[k] = {tank.x+d.x*(0.30+0.06*(k/2))*s,tank.y+d.y*(0.30+0.06*(k/2))*s,
                            d.x*speed,d.y*speed,std::uint32_t(k+1),std::int16_t(210-k),std::uint8_t(owner),k%3==0};
            ++f.tanks[owner].bullets_fired;
        }
    }
};

volatile float bench_sink = 0;

bool bench(const Scratch& files, int cpu) {
    double features10 = 0, hydra = 0, fastroll = 0;
    {
        const Pin pin(cpu);
        require(pin.pinned(), "pin benchmark CPU");
        unsigned eax=0,ebx=0,ecx=0,edx=0;
        if (__get_cpuid_max(0,nullptr) >= 0x1a) __cpuid_count(0x1a,0,eax,ebx,ecx,edx);
        std::cout << "Pinned logical CPU " << cpu << ", CPUID hybrid core type 0x" << std::hex << (eax>>24)
                  << std::dec << ", AVX-VNNI " << (G4Net::has_avxvnni() ? "enabled" : "unavailable") << '\n';
        BenchFeatures fixture;
        Obs obs;
        for (int n : {0,5,10}) {
            fixture.bullets(n);
            const auto label = "both_v4 features, " + std::to_string(n) + " bullets, <4 scales";
            const double result = latency(label.c_str(),[&](int i) {
                obs.extract(fixture.f,fixture.round.maze,fixture.round.trackers,55+(i%7));
                bench_sink = obs.self[i%2][i%G4_SELF_DIM];
            });
            if (n == 10) features10 = result;
        }
        random_net(512,0,files.net);
        const auto fp = G4Net::load(files.net,G4Quant::fp32);
        const auto i8 = G4Net::load(files.net);
        random_net(256,0,files.net);
        const auto fast = G4Net::load(files.net);
        random_qhead(files.q,512);
        const auto q = G4QHead::load(files.q);
        require(fp && i8 && fast && q, "benchmark models");
        const G4Input inputs[]{obs.input(0),obs.input(1)};
        G4Output out[2];
        float emb[2][512];
        latency("H=512 FP32 full single",[&](int i) { fp->forward_full(inputs[i%2],out[0]); });
        latency("H=512 FP32 full both",[&](int) { fp->forward_both_full(inputs,out); });
        latency("H=512 INT8 full single",[&](int i) { i8->forward_full(inputs[i%2],out[0]); });
        latency("H=512 INT8 full both",[&](int) { i8->forward_both_full(inputs,out); });
        latency("H=512 INT8 policy-only single",[&](int i) { i8->forward_policy_only(inputs[i%2],out[0]); });
        hydra = latency("H=512 INT8 policy-only both",[&](int) { i8->forward_both_policy_only(inputs,out); });
        latency("H=512 INT8 value-only single",[&](int i) { i8->forward_value_only(inputs[i%2],out[0]); });
        latency("H=512 INT8 value-only both",[&](int) { i8->forward_both_value_only(inputs,out); });
        fastroll = latency("H=256 FastRoll INT8 full both",[&](int) { fast->forward_both_full(inputs,out); });
        i8->forward_both_value_only(inputs,out,emb[0],emb[1]);
        float matrix[18][18];
        latency("V4QMAT02 H=512",[&](int) { q->evaluate(emb[0],emb[1],matrix); });
    }

    const int threads = std::clamp(int(std::thread::hardware_concurrency()),1,60);
    constexpr int count = 256, steps = 256, bank = count/2;
    G4VecEnv pool(count,threads,750,929);
    Batch a(bank), b(bank);
    std::mt19937 random(626);
    std::int32_t input[steps][2*count];
    for (auto& tick : input)
        for (auto& action : tick) action = random()%18;
    const auto start = Clock::now();
    for (auto& tick : input) {
        pool.step_range_async(0,bank,tick,a.obs(false),a.result());
        pool.wait();
        pool.step_range_async(bank,count,tick+2*bank,b.obs(false),b.result());
        pool.wait();
    }
    const auto seconds = std::chrono::duration<double>(Clock::now()-start).count();
    std::cout << "G4VecEnv " << threads << " workers, 2 x " << bank << " banks: " << count*steps/seconds
              << " joint/s\n";
    const bool p1 = features10 <= 105, p2 = hydra <= 300, p3 = fastroll <= 150;
    std::cout << "Gate G0 latency: features " << (p1 ? "PASS" : "FAIL")
              << ", Hydra policy " << (p2 ? "PASS" : "FAIL")
              << ", FastRoll " << (p3 ? "PASS" : "FAIL") << '\n';
    return p1 && p2 && p3;
}
} // namespace

int main(int argc, char** argv) {
    try {
        int cpu = 0;
        if (argc == 3 && std::string_view(argv[1]) == "--cpu") cpu = std::stoi(argv[2]);
        else require(argc == 1,"usage: g4_m0_tests [--cpu N]");
        const Scratch files;
        bool ok = true;
        const auto run = [&](const char* name, auto check) {
            try {
                check();
            } catch (const std::exception& e) {
                std::cerr << "FAIL " << name << ": " << e.what() << '\n';
                ok = false;
            }
        };
        run("features",test_features);
        run("network",[&] { test_network(files); });
        run("Q-head",[&] { test_qhead(files); });
        run("VecEnv",test_pool);
        run("benchmark",[&] { require(bench(files,cpu), "pinned latency target"); });
        if (!ok) return 1;
        std::cout << "PASS Gate G0\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
