#pragma once

#include "g4_m2h_cli.hpp"

#include <bit>
#include <cstddef>
#include <fstream>
#include <mutex>
#include <thread>

namespace v4::g4_m2h {
inline constexpr char valcal_magic[] = "G4VCAL01";
inline constexpr char qdata_magic[] = "G4QDAT01";
inline constexpr int q_candidates = 8;
inline constexpr int q_cells = q_candidates * q_candidates;

struct ValCalRecord {
    float self[G4_SELF_DIM];
    float bullets[G4_MAX_BULLETS * G4_BULLET_DIM];
    float mask[G4_MAX_BULLETS];
    float wdl_target[3];
    float search_value;
    std::uint8_t is_close, is_searched;
    std::uint16_t ply;
};

struct QDataLabels {
    std::int32_t rows[q_candidates], cols[q_candidates];
    float q[q_cells], valid[q_cells];
};

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);
static_assert(sizeof(ValCalRecord) == 2268 && offsetof(ValCalRecord, wdl_target) == 2248 &&
              offsetof(ValCalRecord, search_value) == 2260 && offsetof(ValCalRecord, is_close) == 2264 &&
              offsetof(ValCalRecord, is_searched) == 2265 && offsetof(ValCalRecord, ply) == 2266);
static_assert(sizeof(QDataLabels) + 2 * 512 * sizeof(float) == 4672 &&
              offsetof(QDataLabels, q) == 64 && offsetof(QDataLabels, valid) == 320);

class TempDirectory {
public:
    explicit TempDirectory(const std::filesystem::path& parent) {
        auto ticket = SearchClock::now().time_since_epoch().count();
        do {
            path = parent / ("g4-tmp-" + std::to_string(ticket++));
        } while (!std::filesystem::create_directory(path));
    }
    ~TempDirectory() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    std::filesystem::path path;
};

class Shard {
public:
    Shard(const std::filesystem::path& target, const char* magic, std::array<std::int32_t, 3> dims)
        : target_(target), temp_(target.parent_path()), partial_(temp_.path / "shard.bin"),
          stream_(partial_, std::ios::binary | std::ios::trunc) {
        try {
            const std::array<std::int32_t, 4> header{dims[0], dims[1], dims[2], 0};
            stream_.exceptions(std::ios::badbit | std::ios::failbit);
            stream_.write(magic, 8);
            write(header.data(), sizeof(header));
        } catch (...) {
            discard();
            throw;
        }
    }

    ~Shard() { discard(); }

    void write(const std::vector<ValCalRecord>& records) {
        if (records.empty()) return;
        std::lock_guard lock(mutex_);
        count(records.size());
        write(records.data(), records.size() * sizeof(ValCalRecord));
    }

    void write(const float (&emb)[2][G4Net::max_hidden], int hidden, const QDataLabels& labels) {
        std::lock_guard lock(mutex_);
        count(1);
        for (const auto& h : emb) write(h, hidden * sizeof(float));
        write(&labels, sizeof(labels));
    }

    std::int32_t finish() {
        stream_.seekp(20);
        write(&records_, sizeof(records_));
        stream_.close();
        std::filesystem::rename(partial_, target_);
        return records_;
    }

private:
    std::filesystem::path target_;
    TempDirectory temp_;
    std::filesystem::path partial_;
    std::ofstream stream_;
    std::mutex mutex_;
    std::int32_t records_ = 0;

    void count(std::size_t added) {
        if (added > std::size_t(std::numeric_limits<std::int32_t>::max() - records_))
            throw std::runtime_error("Shard record count exceeds the ABI limit");
        records_ += std::int32_t(added);
    }
    void write(const void* data, std::size_t bytes) {
        stream_.write(static_cast<const char*>(data), std::streamsize(bytes));
    }
    void discard() noexcept {
        stream_.exceptions(std::ios::goodbit);
        if (stream_.is_open()) stream_.close();
        std::error_code ec;
        std::filesystem::remove(partial_, ec);
    }
};

inline int default_threads() {
    return int(std::clamp(std::thread::hardware_concurrency(), 1u, 60u));
}

template<class Work>
void parallel_jobs(int count, int threads, Work work) {
    std::atomic<int> next{0};
    std::stop_source stop;
    std::exception_ptr error;
    std::mutex error_mutex;
    std::vector<std::jthread> workers;
    for (int t = 0; t < std::min(count, threads); ++t) {
        workers.emplace_back([&](std::stop_token local_stop) {
            try {
                while (!stop.stop_requested() && !local_stop.stop_requested()) {
                    const int index = next.fetch_add(1, std::memory_order_relaxed);
                    if (index >= count) break;
                    work(index);
                }
            } catch (...) {
                std::lock_guard lock(error_mutex);
                if (!error) error = std::current_exception();
                stop.request_stop();
            }
        });
    }
    for (auto& worker : workers) worker.join();
    if (error) std::rethrow_exception(error);
}

inline std::uint64_t job_seed(std::uint64_t seed, int index) {
    return seed + (std::uint64_t(index) + 1) * 0xd1342543de82ef95ULL;
}

inline void start_game(G4Round& round, std::uint64_t& rng, int cap, double close_probability) {
    round.begin(std::uint32_t(next_random(rng)), cap, 0);
    if (v3_unit(rng) < close_probability) g4_close_synth(round, rng);
}
} // namespace v4::g4_m2h
