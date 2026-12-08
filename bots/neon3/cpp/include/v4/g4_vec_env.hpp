#pragma once

#include "g4_features.hpp"
#include "v3_vec_env.hpp"

#include <atomic>
#include <immintrin.h>

namespace v4 {
struct G4CloseSnapshot {
    tt::State state;
    G4SeatTracker trackers[2];
    int active_cap, active_ticks;
};

struct G4Round {
    tt::Simulator sim;
    tt::State state{};
    PublicFrame frame{};
    G4MazeExt maze;
    G4SeatTracker trackers[2];
    V3Referee referee;

    void begin(std::uint32_t seed, int cap, float contempt) {
        tt::Events events;
        state = sim.initial(seed, events);
        referee = {cap, 0};
        frame = snapshot(sim.round(state), state, cap);
        maze.rebuild(frame);
        for (auto& t : trackers) t.reset(frame, contempt);
    }

    void restore(const G4CloseSnapshot& saved, float contempt) {
        tt::copy_state(state, saved.state);
        referee = {saved.active_cap, saved.active_ticks};
        frame = snapshot(sim.round(state), state, referee.active_cap);
        maze.rebuild(frame);
        std::copy_n(saved.trackers, 2, trackers);
        for (auto& tracker : trackers) tracker.contempt_c = contempt;
    }

    V3Step step(int a, int b, tt::Events& events) {
        return step(action_bits(a), action_bits(b), a, b, events);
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

inline void g4_close_synth(G4Round& round, std::uint64_t& rng) {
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
    const int last_tick = int(std::int64_t(round.referee.active_cap) * 7 / 10);
    round.referee.active_ticks = static_cast<int>(v3_uniform(rng, last_tick + 1));
    round.frame = snapshot(walls, round.state, round.referee.active_cap);
    for (auto& tracker : round.trackers) tracker.reset(round.frame, tracker.contempt_c);
}

struct G4Observations {
    float* self = nullptr;
    float* bullets = nullptr;
    float* mask = nullptr;
    std::uint8_t* natural = nullptr;
    float* poses = nullptr;
    float* v3_self = nullptr;
    float* v3_bul = nullptr;
    float* v3_mask = nullptr;

    void write(std::size_t env, const G4Round& round, bool is_natural, const bool* fired = nullptr) const {
        const auto& frame = round.frame;
        const auto& maze = round.maze;
        const auto& trackers = round.trackers;
        if (natural) natural[env] = is_natural;
        if (poses) {
            for (int p = 0; p < 2; ++p) {
                auto* pose = poses + (2*env+p)*4;
                const auto& tank = frame.tanks[p];
                pose[0] = float(tank.x / frame.scale);
                pose[1] = float(tank.y / frame.scale);
                pose[2] = float(tank.rotation);
                pose[3] = fired && fired[p] ? 1.0f : 0.0f;
            }
        }
        if (self && bullets && mask)
            extract_g4_both(frame, maze, trackers, round.referee.active_ticks,
                self + 2*env*G4_SELF_DIM, bullets + 2*env*G4_MAX_BULLETS*G4_BULLET_DIM,
                mask + 2*env*G4_MAX_BULLETS);
        if (v3_self && v3_bul && v3_mask) {
            const v3_detail::Ballistics paths(frame, maze.geometry(), trackers[0], 0, &trackers[1]);
            for (int p = 0; p < 2; ++p) {
                const auto sample = 2*env+p;
                extract_v3_features(frame, maze, paths, trackers[p], p, round.referee.active_ticks,
                    v3_self + sample*V3_SELF_DIM, v3_bul + sample*V3_MAX_BULLETS*V3_BULLET_DIM,
                    v3_mask + sample*V3_MAX_BULLETS);
            }
        }
    }
};

class G4VecEnv {
    struct Environment {
        G4Round round;
        std::uint64_t seeds = 0, curriculum_rng = 0, sampling_rng = 0;
        bool natural = true;

        void reseed(std::uint64_t master, std::size_t index) {
            std::uint64_t source = master + 0xd1342543de82ef95ULL * index;
            seeds = next_random(source);
            curriculum_rng = next_random(source);
            sampling_rng = next_random(source);
        }
    };

    struct Worker {
        static constexpr unsigned capacity = 64, minimum = 16;
        std::array<G4CloseSnapshot, capacity> snapshots;
        unsigned head = 0, size = 0;
        std::exception_ptr error;
    };

    enum class Operation { reset, step, scripted };
    struct Job {
        Operation operation;
        std::size_t start, end;
        std::uint64_t seed = 0;
        const std::int32_t* actions = nullptr;
        G4Observations observations{};
        V3Outcomes outcomes{};
        int seat = 0, kind = 0;
        std::int32_t* scripted = nullptr;
    };

    std::vector<Environment> envs_;
    const int default_cap_;
    V3Curriculum curriculum_;
    std::vector<Worker> worker_state_;
    std::vector<std::thread> threads_;
    std::mutex caller_;
    // The producer owns job_ until publishing epoch_. Workers finish all
    // writes before decrementing pending_; the next producer waits for zero.
    Job job_{};
    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    alignas(64) std::atomic<unsigned> pending_{0};
    static constexpr std::uint64_t stopped = UINT64_MAX;

    void reset(Environment& env, Worker& worker) {
        const double u = v3_unit(env.curriculum_rng);
        if (u < curriculum_.snap_prob && worker.size >= Worker::minimum) {
            const unsigned index = v3_uniform(env.curriculum_rng, worker.size);
            env.round.restore(worker.snapshots[index], curriculum_.contempt);
            env.natural = false;
            return;
        }
        const int cap = curriculum_.configured
            ? (v3_unit(env.curriculum_rng) < curriculum_.cap750_prob ? 750 : 900)
            : default_cap_;
        env.round.begin(std::uint32_t(next_random(env.seeds)), cap, curriculum_.contempt);
        env.natural = u >= curriculum_.snap_prob + curriculum_.synth_prob;
        if (!env.natural) g4_close_synth(env.round, env.curriculum_rng);
    }

    static void sample(Environment& env, Worker& worker) {
        if (!env.natural || (next_random(env.sampling_rng) & 63) != 0) return;
        const auto& round = env.round;
        const auto& f = round.frame;
        const auto& a = f.tanks[0];
        const auto& b = f.tanks[1];
        const double limit = 2.5*f.scale, dx = a.x-b.x, dy = a.y-b.y;
        if (!a.alive || !b.alive || (!f.bullet_count && dx*dx+dy*dy >= limit*limit)) return;
        auto& out = worker.snapshots[worker.head];
        tt::copy_state(out.state, round.state);
        std::copy_n(round.trackers, 2, out.trackers);
        out.active_cap = round.referee.active_cap;
        out.active_ticks = round.referee.active_ticks;
        worker.head = (worker.head+1) % Worker::capacity;
        worker.size = std::min(worker.size+1, Worker::capacity);
    }

    void run(const Job& job, Worker& worker, unsigned index) {
        const std::size_t count = job.end-job.start;
        const std::size_t begin = job.start + count*index/worker_state_.size();
        const std::size_t end = job.start + count*(index+1)/worker_state_.size();
        for (auto i = begin; i < end; ++i) {
            auto& env = envs_[i];
            const auto j = i-job.start;
            if (job.operation == Operation::reset) {
                env.reseed(job.seed, i);
                reset(env, worker);
                job.observations.write(j, env.round, env.natural);
            } else if (job.operation == Operation::step) {
                const int a = v3_legal_action(job.actions[2*j]), b = v3_legal_action(job.actions[2*j+1]);
                tt::Events events;
                const auto step = env.round.step(a, b, events);
                const auto& out = job.outcomes;
                if (out.dones) out.dones[j] = step.result.done;
                if (out.truncs) out.truncs[j] = step.result.truncated;
                if (out.winners) out.winners[j] = step.result.winner;
                for (int p = 0; p < 2; ++p) {
                    if (out.rewards) out.rewards[2*j+p] = step.reward(p);
                    if (out.died) out.died[2*j+p] = step.died[p];
                }
                bool fired[2]{};
                if (job.observations.poses)
                    for (const auto& event : events)
                        if (event.kind == tt::Kind::fire) fired[event.actor] = true;
                if (step.result.done) reset(env, worker);
                else sample(env, worker);
                job.observations.write(j, env.round, env.natural, fired);
            } else {
                const auto& r = env.round;
                const int p = job.seat;
                job.scripted[j] = job.kind == 1 ? tracking_action(r.frame, r.maze, r.trackers[p], p)
                                                 : tactical_action(r.frame, r.maze, r.trackers[p], p);
            }
        }
    }

    void worker_loop(unsigned index) {
        auto& worker = worker_state_[index];
        std::uint64_t seen = 0;
        for (;;) {
            auto next = epoch_.load(std::memory_order_acquire);
            for (int i = 0; i < 2000 && next == seen; ++i) {
                _mm_pause();
                next = epoch_.load(std::memory_order_acquire);
            }
            if (next == seen) {
                epoch_.wait(seen, std::memory_order_acquire);
                next = epoch_.load(std::memory_order_acquire);
            }
            if (next == stopped) return;
            seen = next;
            try {
                run(job_, worker, index);
            } catch (...) {
                worker.error = std::current_exception();
            }
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_all();
        }
    }

    void wait_locked() {
        for (auto count = pending_.load(std::memory_order_acquire); count;
             count = pending_.load(std::memory_order_acquire))
            pending_.wait(count, std::memory_order_acquire);
        if (!in_flight_) return;
        in_flight_ = false;
        for (auto& worker : worker_state_)
            if (worker.error) std::rethrow_exception(worker.error);
    }

    bool in_flight_ = false;

    void issue(const Job& job) {
        wait_locked();
        if (job.start == job.end) return;
        for (auto& worker : worker_state_) worker.error = {};
        job_ = job;
        in_flight_ = true;
        pending_.store(unsigned(threads_.size()), std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
    }

    void stop() {
        epoch_.store(stopped, std::memory_order_release);
        epoch_.notify_all();
        for (auto& t : threads_) t.join();
    }

    void validate(int start, int end) const {
        if (start < 0 || end < start || std::size_t(end) > envs_.size())
            throw std::out_of_range("Gen 4 environment range");
    }

public:
    G4VecEnv(int count, int threads, int cap, std::uint64_t seed)
        : envs_(count > 0 ? count : throw std::invalid_argument("Expected positive environment count")),
          default_cap_(cap > 0 ? cap : G4_DEFAULT_ACTIVE_CAP),
          worker_state_(std::clamp(threads, 1, count)) {
        prewarm_footprints();
        threads_.reserve(worker_state_.size());
        try {
            for (unsigned i = 0; i < worker_state_.size(); ++i)
                threads_.emplace_back([this, i] { worker_loop(i); });
            reset_all(seed, {});
        } catch (...) {
            stop();
            throw;
        }
    }

    ~G4VecEnv() {
        for (auto count = pending_.load(std::memory_order_acquire); count;
             count = pending_.load(std::memory_order_acquire))
            pending_.wait(count, std::memory_order_acquire);
        stop();
    }

    int size() const { return int(envs_.size()); }

    void wait() {
        const std::lock_guard lock(caller_);
        wait_locked();
    }

    void set_curriculum(float snap, float synth, float cap750, float contempt) {
        const std::lock_guard lock(caller_);
        wait_locked();
        const auto probability = [](double p) { return std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0; };
        curriculum_ = {probability(snap), probability(synth), probability(cap750), contempt, true};
        for (auto& env : envs_)
            for (auto& tracker : env.round.trackers) tracker.contempt_c = contempt;
    }

    void reset_all(std::uint64_t seed, G4Observations out) {
        const std::lock_guard lock(caller_);
        issue({Operation::reset, 0, envs_.size(), seed, nullptr, out});
        wait_locked();
    }

    // The caller owns all input/output buffers until wait() returns.
    void step_range_async(int start, int end, const std::int32_t* actions,
                          G4Observations out, V3Outcomes results) {
        const std::lock_guard lock(caller_);
        validate(start, end);
        if (!actions && start != end) throw std::invalid_argument("Missing Gen 4 actions");
        issue({Operation::step, std::size_t(start), std::size_t(end), 0, actions, out, results});
    }

    void step(const std::int32_t* actions, G4Observations out, V3Outcomes results) {
        const std::lock_guard lock(caller_);
        if (!actions) throw std::invalid_argument("Missing Gen 4 actions");
        issue({Operation::step, 0, envs_.size(), 0, actions, out, results});
        wait_locked();
    }

    void scripted_actions_range(int seat, int kind, int start, int end, std::int32_t* out) {
        const std::lock_guard lock(caller_);
        validate(start, end);
        if ((seat != 0 && seat != 1) || (kind != 1 && kind != 2) || (!out && start != end))
            throw std::invalid_argument("Invalid Gen 4 scripted action request");
        issue({Operation::scripted, std::size_t(start), std::size_t(end), 0, nullptr, {}, {}, seat, kind, out});
        wait_locked();
    }
};
} // namespace v4
