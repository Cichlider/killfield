#pragma once

#include "v3_features.hpp"
#include "vec_env.hpp"

#include <exception>
#include <stdexcept>

namespace v4 {
inline int v3_legal_action(int action) {
    return action >= 0 && action < V3_NUM_ACTIONS ? action : IDLE_ACTION;
}

struct V3Step {
    Result result{};
    std::uint8_t died[2]{};

    float reward(int seat) const {
        if (result.winner == 0 || result.winner == 1)
            return result.winner == seat ? 1.0f : -1.0f;
        return 0.0f;
    }
};

struct V3Referee {
    int active_cap = V3_DEFAULT_ACTIVE_CAP;
    int active_ticks = 0;
    int settling_ticks = 0;

    V3Step step(tt::Simulator& sim, tt::State& state, tt::Input a, tt::Input b,
                tt::Events& events) {
        const bool alive[2] = {state.tanks[0].alive, state.tanks[1].alive};
        if (alive[0] && alive[1]) ++active_ticks;
        else ++settling_ticks;
        tt::set_inputs(state, a, b);
        sim.step<tt::Mode::exact>(state, events);

        V3Step out;
        for (int p = 0; p < 2; ++p) out.died[p] = alive[p] && !state.tanks[p].alive;
        if (state.frozen) {
            const int winner = state.tanks[0].alive ? 0 : state.tanks[1].alive ? 1 : -1;
            out.result = {true, false, winner};
        } else if (state.tanks[0].alive && state.tanks[1].alive && active_ticks >= active_cap) {
            out.result = {true, true, 2};
        } else if (std::int64_t(active_ticks) + settling_ticks >= std::int64_t(active_cap) + 260) {
            throw std::logic_error("Round failed to freeze within the settling safety cap");
        }
        return out;
    }
};

struct V3CloseSnapshot {
    tt::State state{};
    V3SeatTracker trackers[2];
    int active_cap, active_ticks;
    std::uint32_t round_seed;
};
static_assert(std::is_trivially_copyable_v<V3CloseSnapshot>);

class V3Round {
public:
    tt::Simulator sim;
    tt::State state{};
    PublicFrame frame{};
    MazeCache maze;
    V3SeatTracker trackers[2];
    V3Referee referee;

    explicit V3Round(const tt::Round* geometry = nullptr) : sim(geometry) {}

    void begin(std::uint32_t seed, int cap, float contempt) {
        tt::Events events;
        state = sim.initial(seed, events);
        rebuild(cap, 0, contempt);
    }

    void rebuild(int cap, int ticks, float contempt) {
        referee = {cap, ticks};
        frame = snapshot(sim.round(state), state, cap);
        maze.rebuild(frame);
        for (auto& tracker : trackers) tracker.reset(frame, contempt);
    }

    void save(V3CloseSnapshot& out) const {
        assert(state.tanks[0].alive && state.tanks[1].alive);
        tt::copy_state(out.state, state);
        std::memcpy(out.trackers, trackers, sizeof(trackers));
        out.active_cap = referee.active_cap;
        out.active_ticks = referee.active_ticks;
        out.round_seed = state.seed;
    }

    void restore(const V3CloseSnapshot& saved) {
        tt::copy_state(state, saved.state);
        assert(state.seed == saved.round_seed);
        referee = {saved.active_cap, saved.active_ticks};
        std::memcpy(trackers, saved.trackers, sizeof(trackers));
        frame = snapshot(sim.round(state), state, referee.active_cap);
        maze.rebuild(frame);
    }

    V3Step step(tt::Input a, tt::Input b, int action0, int action1, tt::Events& events) {
        const auto out = referee.step(sim, state, a, b, events);
        const auto after = snapshot(sim.round(state), state, referee.active_cap);
        trackers[0].observe(frame, after, 0, action0);
        trackers[1].observe(frame, after, 1, action1);
        frame = after;
        return out;
    }
};

struct V3Observations {
    float* self;
    float* bullets;
    float* mask;
    std::uint8_t* natural;

    void write(std::size_t env, const V3Round& round, bool is_natural) const {
        if (natural) natural[env] = is_natural;
        if (!self || !bullets || !mask) return;
        const auto& frame = round.frame;
        const auto& maze = round.maze;
        const auto& trackers = round.trackers;
        const v3_detail::Ballistics paths(frame, maze.geometry(), trackers[0], 0, &trackers[1]);
        for (int p = 0; p < 2; ++p) {
            const auto sample = env * 2 + p;
            extract_v3_features(frame, maze, paths, trackers[p], p, round.referee.active_ticks,
                                self + sample * V3_SELF_DIM,
                                bullets + sample * V3_MAX_BULLETS * V3_BULLET_DIM,
                                mask + sample * V3_MAX_BULLETS);
        }
    }
};

struct V3Outcomes {
    float* rewards;
    std::uint8_t* dones;
    std::uint8_t* truncs;
    std::int32_t* winners;
    std::uint8_t* died;
};

struct V3Curriculum {
    double snap_prob = 0.0, synth_prob = 0.0, cap750_prob = 0.0;
    float contempt = 0.0f;
    bool configured = false;
};

inline double v3_unit(std::uint64_t& rng) {
    return double(next_random(rng) >> 11) * 0x1p-53;
}

inline unsigned v3_uniform(std::uint64_t& rng, unsigned count) {
    const auto bound = std::uint64_t(count);
    const auto threshold = -bound % bound;
    auto bits = next_random(rng);
    while (bits < threshold) bits = next_random(rng);
    return static_cast<unsigned>(bits % bound);
}

inline void v3_close_synth(V3Round& round, std::uint64_t& rng) {
    const auto& walls = round.sim.round(round.state);
    const auto& maze = round.maze;
    const unsigned count = walls.reachable_count;
    int pair[2]{};
    unsigned seen = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto a = walls.reachable[i];
        const int src = a.x * walls.h + a.y;
        for (unsigned j = i + 1; j < count; ++j) {
            const auto b = walls.reachable[j];
            const int dst = b.x * walls.h + b.y;
            const int distance = maze.bfs_dist[src][dst];
            if (distance < 1 || distance > 4) continue;
            if (v3_uniform(rng, ++seen) == 0) {
                pair[0] = src;
                pair[1] = dst;
            }
        }
    }
    if (!seen) throw std::logic_error("No reachable close-start pair");
    if (v3_uniform(rng, 2)) std::swap(pair[0], pair[1]);
    for (int p = 0; p < 2; ++p) {
        const auto center = maze.center(pair[p]);
        auto& tank = round.state.tanks[p];
        tank.rotation = tt::detail::norm(10.0 * v3_uniform(rng, 36));
        tank.x = center.x + (v3_unit(rng) - 0.5) * 0.24 * walls.scale;
        tank.y = center.y + (v3_unit(rng) - 0.5) * 0.24 * walls.scale;
        if (tt::detail::touches(walls, tank)) {
            tank.x = center.x;
            tank.y = center.y;
        }
        if (tt::detail::touches(walls, tank))
            throw std::logic_error("Close-start tank intersects a wall at its cell center");
        round.state.tank_fields[p][0] = pair[p] / walls.h;
        round.state.tank_fields[p][1] = pair[p] % walls.h;
    }
    const auto& a = round.state.tanks[0];
    const auto& b = round.state.tanks[1];
    if (std::hypot(a.x - b.x, a.y - b.y) < 0.70 * walls.scale)
        throw std::logic_error("Close-start tanks are less than 0.70 cells apart");
    const int last_tick = round.referee.active_cap * 7 / 10;
    round.referee.active_ticks = static_cast<int>(v3_uniform(rng, last_tick + 1));
    round.frame = snapshot(walls, round.state, round.referee.active_cap);
    for (auto& tracker : round.trackers) tracker.reset(round.frame, tracker.contempt_c);
}

class V3VecEnv {
    struct Environment {
        V3Round round;
        std::uint64_t seeds = 0, curriculum_rng = 0, sampling_rng = 0;
        bool natural = true;

        void reseed(std::uint64_t master, std::size_t index) {
            std::uint64_t source = master + 0xd1342543de82ef95ULL * index;
            seeds = next_random(source);
            curriculum_rng = next_random(source);
            sampling_rng = next_random(source);
        }
    };

    static constexpr std::size_t snapshot_capacity = 2048;
    static constexpr std::size_t minimum_snapshots = 128;
    std::vector<Environment> envs_;
    const int default_cap_;
    V3Curriculum curriculum_;
    std::vector<V3CloseSnapshot> snapshots_;
    std::size_t snapshot_head_ = 0;
    std::mutex snapshot_mutex_;
    std::vector<std::thread> workers_;
    std::mutex caller_mutex_, worker_mutex_;
    std::condition_variable ready_, finished_;
    std::uint64_t epoch_ = 0;
    std::size_t pending_ = 0;
    bool stopping_ = false;
    void* job_ = nullptr;
    void (*run_job_)(void*, std::size_t, std::size_t) = nullptr;
    std::exception_ptr error_;

    void worker(std::size_t begin, std::size_t end) {
        std::uint64_t epoch = 0;
        std::unique_lock lock(worker_mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || epoch_ != epoch; });
            if (stopping_) return;
            epoch = epoch_;
            const auto run = run_job_;
            auto* job = job_;
            lock.unlock();
            std::exception_ptr error;
            try {
                run(job, begin, end);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            if (error && !error_) error_ = error;
            if (--pending_ == 0) finished_.notify_one();
        }
    }

    template<class Job>
    void dispatch(Job job) {
        const std::lock_guard caller(caller_mutex_);
        std::unique_lock lock(worker_mutex_);
        error_ = {};
        job_ = &job;
        run_job_ = [](void* ptr, std::size_t begin, std::size_t end) {
            (*static_cast<Job*>(ptr))(begin, end);
        };
        pending_ = workers_.size();
        ++epoch_;
        ready_.notify_all();
        finished_.wait(lock, [&] { return pending_ == 0; });
        if (error_) std::rethrow_exception(error_);
    }

    void shutdown() {
        {
            const std::lock_guard lock(worker_mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    bool pick_snapshot(Environment& env) {
        V3CloseSnapshot saved;
        {
            const std::lock_guard lock(snapshot_mutex_);
            if (snapshots_.size() < minimum_snapshots) return false;
            const auto index = v3_uniform(env.curriculum_rng, static_cast<unsigned>(snapshots_.size()));
            std::memcpy(&saved, &snapshots_[index], sizeof(saved));
        }
        env.round.restore(saved);
        return true;
    }

    void reset(Environment& env) {
        const double u = v3_unit(env.curriculum_rng);
        if (u < curriculum_.snap_prob && pick_snapshot(env)) {
            env.natural = false;
            return;
        }
        const int cap = curriculum_.configured
            ? (v3_unit(env.curriculum_rng) < curriculum_.cap750_prob ? 750 : 900)
            : default_cap_;
        env.round.begin(static_cast<std::uint32_t>(next_random(env.seeds)), cap, curriculum_.contempt);
        env.natural = u >= curriculum_.snap_prob + curriculum_.synth_prob;
        if (!env.natural) v3_close_synth(env.round, env.curriculum_rng);
    }

    void sample(Environment& env) {
        if (!env.natural || (next_random(env.sampling_rng) & 63) != 0) return;
        const auto& f = env.round.frame;
        const auto& a = f.tanks[0];
        const auto& b = f.tanks[1];
        if (!a.alive || !b.alive) return;
        if (!f.bullet_count && std::hypot(a.x - b.x, a.y - b.y) >= 2.5 * f.scale) return;
        const std::lock_guard lock(snapshot_mutex_);
        if (snapshots_.size() < snapshot_capacity) snapshots_.emplace_back();
        env.round.save(snapshots_[snapshot_head_]);
        snapshot_head_ = (snapshot_head_ + 1) % snapshot_capacity;
    }

public:
    V3VecEnv(int count, int threads, int default_cap, std::uint64_t seed)
        : envs_(count), default_cap_(default_cap > 0 ? default_cap : V3_DEFAULT_ACTIVE_CAP) {
        prewarm_footprints();
        snapshots_.reserve(snapshot_capacity);
        threads = std::clamp(threads, 1, count);
        workers_.reserve(threads);
        try {
            for (int i = 0; i < threads; ++i) {
                const auto begin = envs_.size() * i / threads;
                const auto end = envs_.size() * (i + 1) / threads;
                workers_.emplace_back([this, begin, end] { worker(begin, end); });
            }
            reset_all(seed, {});
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~V3VecEnv() { shutdown(); }

    void set_curriculum(float snap, float synth, float cap750, float contempt) {
        const std::lock_guard lock(caller_mutex_);
        const auto probability = [](double p) {
            return std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0;
        };
        curriculum_ = {probability(snap), probability(synth), probability(cap750), contempt, true};
        for (auto& env : envs_)
            for (auto& tracker : env.round.trackers)
                tracker.contempt_c = contempt;
    }

    void reset_all(std::uint64_t seed, V3Observations out) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                envs_[i].reseed(seed, i);
                reset(envs_[i]);
                out.write(i, envs_[i].round, envs_[i].natural);
            }
        });
    }

    void step(const std::int32_t* actions, V3Observations out, V3Outcomes results) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                auto& env = envs_[i];
                const int a = v3_legal_action(actions[2 * i]);
                const int b = v3_legal_action(actions[2 * i + 1]);
                tt::Events events;
                const auto step = env.round.step(action_bits(a), action_bits(b), a, b, events);
                results.dones[i] = step.result.done;
                results.truncs[i] = step.result.truncated;
                results.winners[i] = step.result.winner;
                for (int p = 0; p < 2; ++p) {
                    results.rewards[2 * i + p] = step.reward(p);
                    if (results.died) results.died[2 * i + p] = step.died[p];
                }
                if (step.result.done) reset(env);
                else sample(env);
                out.write(i, env.round, env.natural);
            }
        });
    }

    void scripted_actions(int seat, int kind, std::int32_t* out) {
        dispatch([&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                const auto& r = envs_[i].round;
                out[i] = kind == 1 ? tracking_action(r.frame, r.maze, r.trackers[seat], seat)
                                   : tactical_action(r.frame, r.maze, r.trackers[seat], seat);
            }
        });
    }
};
} // namespace v4
