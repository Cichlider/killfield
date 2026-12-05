#pragma once

#include "features.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace v4 {
// The simulator bridge is the only production code that projects a State.
inline PublicFrame snapshot(const tt::Round& round, const tt::State& state, int max_frames) {
    PublicFrame out{};
    out.w = round.w;
    out.h = round.h;
    out.scale = round.scale;
    out.half = round.half;
    out.display_scale = round.display_scale;
    out.reachable_count = round.reachable_count;
    std::copy_n(round.cells, round.w * round.h, out.cells);
    out.frame = state.frame;
    out.round_start_frame = state.round_start_frame;
    out.max_frames = max_frames;
    for (int p = 0; p < 2; ++p) {
        const auto& t = state.tanks[p];
        out.tanks[p] = {t.x, t.y, t.rotation, t.alive, t.bullets_fired};
    }
    out.bullet_count = state.bullet_count;
    for (int i = 0; i < out.bullet_count; ++i) {
        const auto& b = state.bullets[i];
        out.bullets[i] = {b.x, b.y, b.x_speed, b.y_speed, b.id, b.lifetime, b.owner,
                          b.has_bounced};
    }
    return out;
}

struct Observations {
    float* self;
    float* bullets;
    float* mask;

    void write(std::size_t env, const PublicFrame& frame, const MazeCache& maze,
               const SeatTracker (&tracker)[2]) const {
        const detail::Ballistics ballistics(frame, maze.geometry());
        for (int seat = 0; seat < 2; ++seat) {
            const auto sample = env * 2 + seat;
            extract_features(frame, maze, ballistics, tracker[seat], seat, self + sample * SELF_DIM,
                             bullets + sample * MAX_BULLETS * BULLET_DIM, mask + sample * MAX_BULLETS);
        }
    }
};

struct Outcomes {
    float* rewards;
    std::uint8_t* dones;
    std::uint8_t* truncs;
    std::int32_t* winners;
};

struct Result {
    bool done = false;
    bool truncated = false;
    int winner = -1;
};

inline Result round_result(const tt::State& state, int max_frames) {
    if (tt::phase(state) == tt::Phase::frozen) {
        const int winner = state.tanks[0].alive ? 0 : state.tanks[1].alive ? 1 : -1;
        return {true, false, winner};
    }
    if (state.frame - state.round_start_frame >= std::uint64_t(max_frames))
        return {true, true, -2};
    return {};
}

inline std::uint64_t next_random(std::uint64_t& stream) {
    auto bits = (stream += 0x9e3779b97f4a7c15ULL);
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    return bits ^ (bits >> 31);
}

inline int random_action(std::uint64_t& stream) {
    constexpr auto limit = UINT64_MAX - (UINT64_MAX % NUM_ACTIONS);
    auto value = next_random(stream);
    while (value >= limit) value = next_random(stream);
    return int(value % NUM_ACTIONS);
}

inline int pursuit_action(const PublicFrame& frame, const MazeCache& maze, int seat,
                          tt::Point from) {
    const auto& own = frame.tanks[seat];
    const auto& opp = frame.tanks[1 - seat];
    if (!own.alive || !opp.alive) return IDLE_ACTION;
    const tt::Point here{own.x, own.y}, there{opp.x, opp.y};
    const auto facing = Ego(own.rotation).fwd;
    auto goal = there;
    const int source = maze.cell(own.x, own.y), target = maze.cell(opp.x, opp.y);
    if (!muzzle_los(maze, from, there) && source != target)
        goal = maze.center(maze.next_cell(source, target, facing));
    const auto delta = displacement(goal, here);
    const double bearing = std::atan2(delta.x, -delta.y) / tt::deg;
    const double error = tt::detail::norm(bearing - own.rotation);
    const int turn = error > 5.0 ? 1 : error < -5.0 ? -1 : 0;
    const int throttle = std::abs(error) <= 35.0 && dot(delta, delta) > 0.0 ? 1 : 0;
    return encode_action(throttle, turn, false);
}

inline int tracking_action(const PublicFrame& frame, const MazeCache& maze,
                           const SeatTracker& tracker, int seat) {
    if (!frame.tanks[seat].alive || !frame.tanks[1 - seat].alive) return IDLE_ACTION;
    const auto from = muzzle(frame, seat);
    if (straight_shot(frame, maze, seat, from))
        return encode_action(0, 0, tracker.own_trigger_released);
    return pursuit_action(frame, maze, seat, from);
}

inline int tactical_action(const PublicFrame& frame, const MazeCache& maze,
                           const SeatTracker& tracker, int seat) {
    const auto& own = frame.tanks[seat];
    if (!own.alive) return IDLE_ACTION;
    float self[SELF_DIM], bullets[MAX_BULLETS * BULLET_DIM], mask[MAX_BULLETS];
    extract_features(frame, maze, tracker, seat, self, bullets, mask);

    const int preferred = pursuit_action(frame, maze, seat, muzzle(frame, seat)) / 2;
    const float* survival = self + DODGE_9;
    const float best_survival = *std::max_element(survival, survival + DODGE_MOVES);
    int move = preferred;
    int best_error = DODGE_MOVES;
    for (int m = 0; m < DODGE_MOVES; ++m) {
        if (survival[m] != best_survival) continue;
        const int turn_error = std::abs(m % 3 - preferred % 3);
        const int throttle_error = std::abs(m / 3 - preferred / 3);
        const int error = 3 * turn_error + throttle_error;
        if (error < best_error) {
            move = m;
            best_error = error;
        }
    }
    const bool fire = tracker.own_trigger_released && own.bullets_fired < 5 &&
                      self[SELF_AIM_HITS_OPP] && !self[SELF_AIM_SELF_SUICIDE] &&
                      self[SELF_AIM_T_OPP] <= 35.0f / detail::CPA_FRAMES;
    return move * 2 + int(fire);
}

class VecEnv {
    struct Environment {
        tt::Simulator sim;
        tt::State state{};
        PublicFrame frame{};
        MazeCache maze;
        SeatTracker trackers[2];
        std::uint64_t seeds{}, bot_random[2]{};

        void reseed(std::uint64_t master, std::size_t index) {
            std::uint64_t source = master + 0xd1342543de82ef95ULL * index;
            seeds = next_random(source);
            for (auto& stream : bot_random) stream = next_random(source);
        }

        void reset(int max_frames, bool features) {
            tt::Events events;
            state = sim.initial(static_cast<std::uint32_t>(next_random(seeds)), events);
            if (!features) return;
            frame = snapshot(sim.round(state), state, max_frames);
            maze.rebuild(frame);
            for (auto& tracker : trackers) tracker.reset();
        }
    };

    std::vector<Environment> envs_;
    int max_frames_;
    bool features_;
    std::vector<std::thread> workers_;
    std::mutex caller_mutex_, worker_mutex_;
    std::condition_variable ready_, finished_;
    std::uint64_t epoch_ = 0;
    std::size_t pending_ = 0;
    bool stopping_ = false;
    void* job_ = nullptr;
    void (*run_job_)(void*, std::size_t, std::size_t) = nullptr;

    void worker(std::size_t begin, std::size_t end) {
        std::uint64_t epoch = 0;
        std::unique_lock lock(worker_mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || epoch_ != epoch; });
            if (stopping_) return;
            epoch = epoch_;
            auto run = run_job_;
            auto job = job_;
            lock.unlock();
            run(job, begin, end);
            lock.lock();
            if (--pending_ == 0) finished_.notify_one();
        }
    }

    template<class Job>
    void dispatch(Job job) {
        const std::lock_guard caller(caller_mutex_);
        std::unique_lock lock(worker_mutex_);
        job_ = &job;
        run_job_ = [](void* job, std::size_t begin, std::size_t end) {
            (*static_cast<Job*>(job))(begin, end);
        };
        pending_ = workers_.size();
        ++epoch_;
        ready_.notify_all();
        finished_.wait(lock, [&] { return pending_ == 0; });
    }

    void shutdown() {
        {
            const std::lock_guard lock(worker_mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    static int legal_action(int action) {
        return action >= 0 && action < NUM_ACTIONS ? action : IDLE_ACTION;
    }

public:
    // features=false is used by the bare-simulator benchmark with the same dispatch.
    VecEnv(int num_envs, int num_threads, int max_frames, std::uint64_t seed, bool features = true)
        : envs_(num_envs), max_frames_(max_frames > 0 ? max_frames : DEFAULT_MAX_FRAMES),
          features_(features) {
        prewarm_footprints();
        const auto count = std::size_t(std::clamp(num_threads, 1, num_envs));
        workers_.reserve(count);
        try {
            for (std::size_t i = 0; i < count; ++i) {
                const auto begin = envs_.size() * i / count;
                const auto end = envs_.size() * (i + 1) / count;
                workers_.emplace_back([this, begin, end] { worker(begin, end); });
            }
            reset_all(seed, {});
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~VecEnv() { shutdown(); }

    void reset_all(std::uint64_t seed, Observations out) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                auto& env = envs_[i];
                env.reseed(seed, i);
                env.reset(max_frames_, features_);
                if (out.self) out.write(i, env.frame, env.maze, env.trackers);
            }
        });
    }

    void step(const std::int32_t* actions, Observations out, Outcomes results) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                auto& env = envs_[i];
                const int a0 = legal_action(actions[i * 2]), a1 = legal_action(actions[i * 2 + 1]);
                tt::set_inputs(env.state, action_bits(a0), action_bits(a1));
                tt::Events events;
                env.sim.step<tt::Mode::exact>(env.state, events);
                const auto result = round_result(env.state, max_frames_);
                results.dones[i] = result.done;
                results.truncs[i] = result.truncated;
                results.winners[i] = result.winner;
                const float reward = result.winner == 0 ? 1.0f : result.winner == 1 ? -1.0f : 0.0f;
                results.rewards[i * 2] = reward;
                results.rewards[i * 2 + 1] = reward == 0.0f ? 0.0f : -reward;
                if (result.done) {
                    env.reset(max_frames_, features_);
                } else if (features_) {
                    const auto after = snapshot(env.sim.round(env.state), env.state, max_frames_);
                    env.trackers[0].observe(env.frame, after, 0, a0);
                    env.trackers[1].observe(env.frame, after, 1, a1);
                    env.frame = after;
                }
                if (features_) out.write(i, env.frame, env.maze, env.trackers);
            }
        });
    }

    void scripted_actions(int seat, int bot_kind, std::int32_t* out) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                auto& env = envs_[i];
                switch (bot_kind) {
                    case 0: out[i] = random_action(env.bot_random[seat]); break;
                    case 1: out[i] = tracking_action(env.frame, env.maze, env.trackers[seat], seat); break;
                    case 2: out[i] = tactical_action(env.frame, env.maze, env.trackers[seat], seat); break;
                }
            }
        });
    }
};
} // namespace v4
