#include "v4/g4_shard.hpp"

#include <cerrno>
#include <cpuid.h>
#include <random>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sched.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace {
using namespace v4;
using namespace v4::g4_m2h;
namespace fs = std::filesystem;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Options {
    ModelOptions model;
    int frames = 5000, threads = std::min(12, default_threads()), cpu = -1;
    bool functional = true, latency = true, certify = false;
};

Options parse(int argc, char** argv) {
    Options options;
    Args args(argc, argv);
    while (args.more()) {
        const auto flag = args.next();
        const auto val = [&] { return args.value(flag); };
        if (flag == "--weights") options.model.weights = utf8_path(val());
        else if (flag == "--rollout-weights") options.model.rollout = utf8_path(val());
        else if (flag == "--qhead") options.model.qhead = utf8_path(val());
        else if (flag == "--frames-per-mode") options.frames = number<int>(val());
        else if (flag == "--test-threads") options.threads = number<int>(val());
        else if (flag == "--cpu") options.cpu = number<int>(val());
        else if (flag == "--functional-only") options.latency = false;
        else if (flag == "--latency-only") options.functional = false;
        else if (flag == "--certify") options.certify = true;
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    check(options.frames > 0 && options.threads > 0 && options.threads <= 128 &&
          options.cpu >= -1 && (options.functional || options.latency), "Invalid test options");
    if (options.certify)
        check(options.latency && options.frames >= 5000 && !options.model.weights.empty() &&
              !options.model.rollout.empty(), "Certification requires both trained exports and 5,000 frames per mode");
    return options;
}

struct TestFiles {
    TempDirectory dir{fs::temp_directory_path()};
    std::vector<fs::path> paths;

    fs::path make(const char* name) {
        auto path = dir.path / name;
        paths.push_back(path);
        return path;
    }
    ~TestFiles() {
        std::error_code ec;
        for (const auto& path : paths) fs::remove(path, ec);
    }
};

template<std::size_t N>
void save_weights(const fs::path& path, const char* magic, const std::array<std::int32_t, N>& header,
                  const std::vector<float>& weights) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(magic, 8);
    file.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    file.write(reinterpret_cast<const char*>(weights.data()), std::streamsize(weights.size() * sizeof(float)));
    file.close();
}

void fixture_net(const fs::path& path, int hidden) {
    const int stem = hidden == 512 ? 2 : 3, tower = hidden == 512 ? 2 : 0;
    std::vector<float> weights;
    std::mt19937 rng(819 + hidden);
    const auto add = [&](int n, float amplitude, float center = 0) {
        for (int i = 0; i < n; ++i)
            weights.push_back(center + amplitude * (float(int(rng() % 65537) - 32768) / 32768.0f));
    };
    const auto layer = [&](int n, int m) {
        add(n * m, 0.7f / std::sqrt(float(m)));
        add(n, 0.13f);
    };
    add(272, 0.04f);
    add(272, 0.1f, 1);
    layer(96, 28);
    layer(96, 96);
    layer(96, 272);
    layer(96, 96);
    layer(96, 96);
    add(96, 0.23f);
    layer(hidden, 464);
    add(hidden, 0.1f, 1);
    for (int b = 0; b < stem + 2 * tower; ++b) {
        layer(hidden, hidden);
        add(hidden, 0.5f, 0.7f);
        layer(hidden, hidden);
        add(hidden, 0.3f, 0.5f);
    }
    layer(18, hidden);
    layer(3, hidden);
    layer(1, hidden);
    check(weights.size() == (hidden == 512 ? 3465462 : 578806), "fixture network size");
    save_weights(path, G4_NET_MAGIC, g4_net_header(hidden, stem, tower, tower), weights);
}

void fixture_qhead(const fs::path& path, int hidden) {
    std::mt19937 rng(7881);
    std::vector<float> weights((2 * 18 * 16 + 2 * 18) * (hidden + 1));
    for (auto& f : weights) f = float(int(rng() % 201) - 100) * 0.0001f;
    save_weights(path, G4_QMAT_MAGIC, std::array<std::int32_t, 4>{hidden, 18, 16, 0}, weights);
}

void valid_decision(const M2HDecision& decision) {
    check(decision.valid && std::isfinite(decision.elapsed_ms) && std::isfinite(decision.root_value) &&
          std::abs(decision.root_value) <= 1 && std::isfinite(decision.search_value) &&
          std::abs(decision.search_value) <= 1 && decision.action >= 0 && decision.action < actions,
          "invalid M2-H decision");
}

void faceoff(G4Round& round, int seat) {
    PublicFrame start{};
    start.w = start.h = 4;
    start.scale = 400.0 / (start.h + 0.125);
    start.half = std::floor(start.scale / 16.0);
    start.display_scale = (0.55 / 100.0) * start.scale;
    start.reachable_count = start.w * start.h;
    start.max_frames = G4_DEFAULT_ACTIVE_CAP;
    start.tanks[seat] = {1.30 * start.scale, 1.30 * start.scale, 90.0, true, 0};
    start.tanks[1 - seat] = {3.06 * start.scale, 1.30 * start.scale, -90.0, true, 0};
    round.maze.rebuild(start);
    round.sim.bind(&round.maze.geometry());
    round.referee = {start.max_frames, 0};
    round.state = public_hypothesis(start, round.maze, G4SeatTracker{}, seat);
    round.state.crate_timer = 350.0;
    round.frame = snapshot(round.maze.geometry(), round.state, start.max_frames);
    for (auto& tracker : round.trackers) tracker.reset(round.frame);
}

void witness_test(const Models& models) {
    for (int seat = 0; seat < 2; ++seat) {
        G4Round round;
        faceoff(round, seat);
        tt::Events events;
        round.step(IDLE_ACTION + 1, IDLE_ACTION + 1, events);
        for (int i = 0; i < 40 && round.state.alive_count == 2; ++i) {
            Joint a{IDLE_ACTION, IDLE_ACTION};
            a[seat] = i < 6 ? encode_action(-1, 0, false) : encode_action(0, 1, false);
            round.step(a[0], a[1], events);
        }
        check(round.state.tanks[seat].alive && !round.state.tanks[1 - seat].alive &&
              round.frame.bullet_count > 0, "lethal settling fixture");
        auto idle = round.state;
        while (idle.tanks[seat].alive && !idle.frozen)
            detail::survivor_step(round.sim, idle, seat, IDLE_ACTION);
        check(!idle.tanks[seat].alive, "idle should die against the live settling bullet");
        M2HConfig config;
        config.pure = true;
        auto searcher = models.searcher(config);
        int cached = 0;
        double max_cache_ms = 0;
        while (!round.state.frozen) {
            const auto d = searcher.choose(round.frame, round.maze, round.trackers[seat], seat,
                                           round.referee.active_ticks);
            check(d.witness && !(d.action & 1), "expected a verified no-fire survival action");
            cached += d.witness_reused;
            if (d.witness_reused) max_cache_ms = std::max(max_cache_ms, d.elapsed_ms);
            Joint a{IDLE_ACTION, IDLE_ACTION};
            a[seat] = d.action;
            round.step(a[0], a[1], events);
            check(round.state.tanks[seat].alive, "witness failed exact replay");
        }
        check(cached > 0 && round.state.scores[seat] == 1, "witness cache and frozen win");
        std::cout << "SettlingWitnessV2 seat=" << seat << " replay=PASS cached=" << cached
                  << " max-cache-us=" << max_cache_ms * 1000 << '\n';
    }
}

void replay_test(const Models& models) {
    M2HConfig config;
    config.hysteresis = true;
    config.stage1_rows = config.stage1_cols = config.stage2_rows = config.stage2_cols = 2;
    config.stage1_horizon = 1;
    config.stage2_horizon = 2;
    config.stage3_horizon = 3;
    auto first = models.searcher(config), second = models.searcher(config);
    G4Round a, b;
    auto seed1 = job_seed(20261122, 7), seed2 = seed1;
    start_game(a, seed1, 750, 1);
    start_game(b, seed2, 750, 1);
    tt::Events events;
    int full = 0;
    for (int t = 0; t < 20 && a.state.alive_count == 2; ++t) {
        const int seat = t % 2;
        const auto x = first.choose(a.frame, a.maze, a.trackers[seat], seat, a.referee.active_ticks);
        const auto y = second.choose(b.frame, b.maze, b.trackers[seat], seat, b.referee.active_ticks);
        valid_decision(x);
        valid_decision(y);
        check(x.action == y.action && x.completed_stage == y.completed_stage && x.search_value == y.search_value,
              "same seed and completed stages diverged");
        full += x.completed_stage == 3;
        Joint joint{2 * int(v3_uniform(seed1, 9)), 2 * int(v3_uniform(seed1, 9))};
        joint[seat] = x.action;
        a.step(joint[0], joint[1], events);
        b.step(joint[0], joint[1], events);
    }
    check(full > 0, "no complete replay search");
    config.soft_ms = 0;
    auto stopped = models.searcher(config);
    const auto d = stopped.choose(a.frame, a.maze, a.trackers[0], 0, a.referee.active_ticks);
    check(!d.searched() && d.action == d.root_action, "zero search budget must return baseline");

    PayoffMatrix q{2, 2};
    Actions rows, cols;
    rows.add(4);
    rows.add(8);
    cols.add(6);
    cols.add(7);
    float logits[actions]{};
    q.q[1][0] = q.q[1][1] = 0.05f;
    auto solved = solve(q, rows, cols, 4, logits, logits, config, SearchDeadline::max());
    check(solved && solved->selected == 0, "critic margin allowed a weak override");
    q.q[1][0] = q.q[1][1] = 0.15f;
    solved = solve(q, rows, cols, 4, logits, logits, config, SearchDeadline::max());
    check(solved && solved->selected == 1, "critic margin rejected a verified gain");
    check(!solve(q, rows, cols, 10, logits, logits, config, SearchDeadline::max()),
          "missing baseline must not index past the active rows");
    std::cout << "Deterministic replay and tactical margin: PASS (stage3=" << full << ")\n";
}

void stability_test(const Models& models, int threads) {
    std::atomic<int> games{}, settling_games{}, searched{};
    parallel_jobs(100, threads, [&](int i) {
        M2HConfig config;
        config.hysteresis = true;
        auto full = models.searcher(config);
        auto full2 = models.searcher(config);
        config.pure = true;
        auto pure = models.searcher(config);
        auto pure2 = models.searcher(config);
        M2HSearcher* bot[2]{i % 4 == 0 || i % 4 == 1 ? &pure : &full,
                            i % 4 == 0 || i % 4 == 2 ? &pure2 : &full2};
        G4Round round;
        auto seed = job_seed(231617, i);
        start_game(round, seed, 750, 0.5);
        bool settled = false, searched_game = false;
        V3Step step;
        tt::Events events;
        do {
            Joint joint{IDLE_ACTION, IDLE_ACTION};
            for (int p = 0; p < 2; ++p) {
                if (!round.frame.tanks[p].alive) continue;
                const auto d = bot[p]->choose(round.frame, round.maze, round.trackers[p], p,
                                              round.referee.active_ticks);
                valid_decision(d);
                joint[p] = d.action;
                searched_game |= d.searched();
            }
            step = round.step(joint[0], joint[1], events);
            settled |= round.state.alive_count < 2;
        } while (!step.result.done);
        settling_games += settled;
        searched += searched_game;
        ++games;
    });
    check(games == 100 && searched > 0 && settling_games > 0, "expected search and settling in 100-game suite");
    std::cout << "Self-play: PASS games=" << games << " games-with-search=" << searched
              << " games-with-settling=" << settling_games << " NaNs=0 settling-cap-crashes=0\n";
}

std::string read_text(const fs::path& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

#ifdef _WIN32
std::wstring quoted(const std::wstring& arg) {
    std::wstring result = L"\"";
    std::size_t slash = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++slash;
            continue;
        }
        result.append(c == L'"' ? slash * 2 + 1 : slash, L'\\');
        slash = 0;
        result += c;
    }
    result.append(slash * 2, L'\\');
    return result + L'"';
}

struct FileHandles {
    HANDLE in = INVALID_HANDLE_VALUE, out = INVALID_HANDLE_VALUE, err = INVALID_HANDLE_VALUE;
    ~FileHandles() {
        for (auto h : {in, out, err}) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
};
#endif

std::string run_child(const fs::path& program, const std::vector<fs::path>& args,
                      const fs::path& input, TestFiles& files) {
    const auto output = files.make("child.stdout"), error = files.make("child.stderr");
    bool ok;
#ifdef _WIN32
    const auto exe = fs::path(program.native() + L".exe");
    auto command = quoted(exe.native());
    for (const auto& arg : args) command += L" " + quoted(arg.native());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    PROCESS_INFORMATION process{};
    {
        FileHandles handles;
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        handles.in = CreateFileW(input.empty() ? L"NUL" : input.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ, &inherit, OPEN_EXISTING, 0, nullptr);
        handles.out = CreateFileW(output.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit,
                                  CREATE_ALWAYS, 0, nullptr);
        handles.err = CreateFileW(error.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit,
                                  CREATE_ALWAYS, 0, nullptr);
        check(handles.in != INVALID_HANDLE_VALUE && handles.out != INVALID_HANDLE_VALUE &&
              handles.err != INVALID_HANDLE_VALUE, "open child stdio files");
        startup.hStdInput = handles.in;
        startup.hStdOutput = handles.out;
        startup.hStdError = handles.err;
        check(CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                             nullptr, nullptr, &startup, &process), "launch Gen 4 sibling executable");
        CloseHandle(process.hThread);
        DWORD status = 1;
        const DWORD waited = WaitForSingleObject(process.hProcess, 60000);
        if (waited == WAIT_TIMEOUT) {
            TerminateProcess(process.hProcess, 1);
            WaitForSingleObject(process.hProcess, 5000);
        }
        ok = waited == WAIT_OBJECT_0 && GetExitCodeProcess(process.hProcess, &status) && status == 0;
        CloseHandle(process.hProcess);
    }
#else
    std::vector<std::string> owned{program.string()};
    for (const auto& arg : args) owned.push_back(arg.string());
    std::vector<char*> parameters;
    for (auto& arg : owned) parameters.push_back(arg.data());
    parameters.push_back(nullptr);
    posix_spawn_file_actions_t io;
    check(posix_spawn_file_actions_init(&io) == 0, "initialize child stdio");
    const int io_error =
        posix_spawn_file_actions_addopen(&io, 0, input.empty() ? "/dev/null" : input.c_str(), O_RDONLY, 0) |
        posix_spawn_file_actions_addopen(&io, 1, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600) |
        posix_spawn_file_actions_addopen(&io, 2, error.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t child;
    const int launch = io_error ? io_error : posix_spawn(&child, program.c_str(), &io, nullptr, parameters.data(), environ);
    posix_spawn_file_actions_destroy(&io);
    check(launch == 0, "launch Gen 4 sibling executable");
    int status;
    pid_t done;
    do { done = waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
    ok = done == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
    if (!ok) throw std::runtime_error(program.filename().string() + " failed: " + read_text(error));
    return read_text(output);
}

int read_header(std::ifstream& stream, const fs::path& file, const char* magic,
                std::array<std::int32_t, 3> dims, std::size_t record_size) {
    char tag[8];
    std::array<std::int32_t, 4> header{};
    stream.read(tag, 8);
    stream.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    check(bool(stream) && std::string_view(tag, 8) == magic &&
          std::equal(dims.begin(), dims.end(), header.begin()) && header[3] > 0,
          "bad shard magic, dimensions, or count");
    check(fs::file_size(file) == 24 + record_size * header[3], "bad shard record size");
    return header[3];
}

void process_tests(const fs::path& bin, const ModelOptions& model, int hidden, TestFiles& files) {
    const auto input = files.make("serve.stdin");
    std::ofstream(input) << "start 249 0\nact\nact\nstep 0 0\nact\nstep 0 0\nact\nstart 249 1\nact\nquit\n";
    const auto reply = run_child(bin / "serve-v4-g4",
        {"--weights", model.weights, "--rollout-weights", model.rollout, "--qhead", model.qhead,
         "--pure", "--hysteresis", "--dump-stats", "--max-frames", "2"}, input, files);
    std::istringstream lines(reply);
    std::string line;
    const auto next = [&] {
        check(bool(std::getline(lines, line)), "missing stdio line");
        return line;
    };
    const auto action = [&] {
        const int a = number<int>(next());
        check(a >= 0 && a < 32, "illegal stdio button mask");
        return a;
    };
    check(next() == "ready", "bad stdio start reply");
    const int first = action();
    check(action() == first, "repeated act changed the reply");
    action();
    check(action() == 0 && next() == "ready", "done or restart stdio reply");
    action();
    check(!std::getline(lines, line), "unexpected stdio output");
    std::cout << "serve-v4-g4 evaluator wire protocol: PASS\n";

    const auto valcal = files.make("valcal.bin");
    std::cout << run_child(bin / "gen-g4-valcal-data",
        {"--weights", model.weights, "--rollout-weights", model.rollout, "--out", valcal,
         "--games", "4", "--sample-every", "2", "--threads", "2", "--max-frames", "12",
         "--seed", "542", "--pure", "--close-prob", "1"}, {}, files);
    std::ifstream v(valcal, std::ios::binary);
    const int nv = read_header(v, valcal, "G4VCAL01", {272, 10, 28}, 2268);
    for (int i = 0; i < nv; ++i) {
        ValCalRecord record;
        v.read(reinterpret_cast<char*>(&record), sizeof(record));
        check(bool(v) && finite(record.self, 272) && finite(record.bullets, 280) &&
              finite(record.mask, 10) && finite(record.wdl_target, 3) &&
              record.wdl_target[0] + record.wdl_target[1] + record.wdl_target[2] == 1 &&
              std::count(std::begin(record.wdl_target), std::end(record.wdl_target), 1.0f) == 1 &&
              record.search_value == 0 && record.is_searched == 0 && record.is_close <= 1 && record.ply < 12,
              "invalid G4VCAL01 pure record");
    }
    const auto qdata = files.make("qdata.bin");
    std::cout << run_child(bin / "gen-g4-qhead-data",
        {"--weights", model.weights, "--rollout-weights", model.rollout, "--out", qdata,
         "--roots", "10", "--threads", "2", "--horizon", "4", "--stride", "2",
         "--max-frames", "16", "--seed", "782", "--close-prob", "1"}, {}, files);
    std::ifstream q(qdata, std::ios::binary);
    const int nq = read_header(q, qdata, "G4QDAT01", {hidden, 8, 18}, 576 + 8 * hidden);
    check(nq == 10, "Q-head root count");
    for (int i = 0; i < nq; ++i) {
        std::vector<float> emb(2 * hidden);
        QDataLabels labels;
        q.read(reinterpret_cast<char*>(emb.data()), 2 * hidden * sizeof(float));
        q.read(reinterpret_cast<char*>(&labels), sizeof(labels));
        check(bool(q) && finite(emb.data(), 2 * hidden) && finite(labels.q, 64), "non-finite G4QDAT01 field");
        for (auto* list : {labels.rows, labels.cols}) {
            Actions unique;
            for (int a = 0; a < 8; ++a) {
                check(list[a] >= 0 && list[a] < 18 && !unique.contains(list[a]), "invalid Q candidate set");
                unique.add(list[a]);
            }
        }
        for (int k = 0; k < 64; ++k)
            check(labels.valid[k] == 1 && std::abs(labels.q[k]) <= 1, "invalid Q cell");
    }
    std::cout << "Collector ABI headers, records, and payloads: PASS\n";
}

struct Core {
    std::vector<int> cpus;
    int performance = 0;
};

std::vector<Core> topology() {
    std::vector<Core> cores;
#ifdef _WIN32
    DWORD_PTR allowed, system;
    check(GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system), "get process affinity");
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<std::byte> buffer(bytes);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    check(GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes), "get CPU topology");
    for (DWORD offset = 0; offset < bytes;) {
        const auto& item = *reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
        Core core;
        for (int group = 0; group < item.Processor.GroupCount; ++group) {
            const auto& entry = item.Processor.GroupMask[group];
            if (entry.Group != 0) continue;
            for (auto mask = entry.Mask & allowed; mask; mask &= mask - 1)
                core.cpus.push_back(std::countr_zero(mask));
            core.performance = 2 * item.Processor.EfficiencyClass + (std::popcount(entry.Mask) > 1);
        }
        if (!core.cpus.empty()) cores.push_back(std::move(core));
        offset += item.Size;
    }
#else
    cpu_set_t allowed;
    check(sched_getaffinity(0, sizeof(allowed), &allowed) == 0, "get process affinity");
    std::vector<std::string> siblings;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        auto list = read_text(fs::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(cpu)) /
                              "topology/thread_siblings_list");
        if (list.empty()) list = std::to_string(cpu);
        const auto group = std::find(siblings.begin(), siblings.end(), list);
        if (group != siblings.end()) cores[group - siblings.begin()].cpus.push_back(cpu);
        else {
            const int smt = list.find_first_of(",-") != std::string::npos;
            cores.push_back({{cpu}, smt});
            siblings.push_back(std::move(list));
        }
    }
#endif
    std::sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
        return std::tie(a.performance, a.cpus[0]) > std::tie(b.performance, b.cpus[0]);
    });
    return cores;
}

std::string cpu_brand() {
    char brand[49]{};
    if (__get_cpuid_max(0x80000000, nullptr) >= 0x80000004) {
        for (unsigned i = 0; i < 3; ++i) {
            unsigned words[4];
            __cpuid(0x80000002 + i, words[0], words[1], words[2], words[3]);
            std::memcpy(brand + i * 16, words, 16);
        }
    }
    return brand;
}

class Pin {
public:
    explicit Pin(int cpu, bool latency = false) {
#ifdef _WIN32
        old_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
        check(old_ != 0, "set CPU affinity");
        if (latency) {
            const int priority = GetThreadPriority(GetCurrentThread());
            if (priority != THREAD_PRIORITY_ERROR_RETURN &&
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST)) priority_ = priority;
        }
#else
        (void)latency;
        check(sched_getaffinity(0, sizeof(old_), &old_) == 0, "get thread affinity");
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        check(sched_setaffinity(0, sizeof(mask), &mask) == 0, "set CPU affinity");
#endif
    }
    ~Pin() {
#ifdef _WIN32
        if (priority_ != THREAD_PRIORITY_ERROR_RETURN) SetThreadPriority(GetCurrentThread(), priority_);
        SetThreadAffinityMask(GetCurrentThread(), old_);
#else
        sched_setaffinity(0, sizeof(old_), &old_);
#endif
    }
    bool elevated() const {
#ifdef _WIN32
        return priority_ != THREAD_PRIORITY_ERROR_RETURN;
#else
        return false;
#endif
    }
private:
#ifdef _WIN32
    DWORD_PTR old_;
    int priority_ = THREAD_PRIORITY_ERROR_RETURN;
#else
    cpu_set_t old_{};
#endif
};

struct StressFrame {
    std::shared_ptr<const G4MazeExt> maze;
    PublicFrame frame;
    G4SeatTracker trackers[2];
    int ticks;
};

struct Corpus {
    std::vector<StressFrame> combat, mixed;
};

Corpus stress_frames() {
    Corpus corpus;
    for (int game = 0; game < 160 && (corpus.combat.size() < 320 || corpus.mixed.size() < 160); ++game) {
        auto rng = job_seed(48280449, game);
        G4Round round;
        start_game(round, rng, 750, game % 3 == 0 ? 0.0 : 1.0);
        const auto maze = std::make_shared<G4MazeExt>(round.maze);
        tt::Events events;
        for (int tick = 0; tick < 72; ++tick) {
            const bool combat = close(round.frame) || round.frame.bullet_count > 0;
            if (round.state.alive_count == 2 && tick % 3 == 0 && game % 3 != 0 && combat &&
                corpus.combat.size() < 320)
                corpus.combat.push_back({maze, round.frame, {round.trackers[0], round.trackers[1]},
                                         round.referee.active_ticks});
            if (game % 3 == 0 && tick % 4 == 0 && corpus.mixed.size() < 160)
                corpus.mixed.push_back({maze, round.frame, {round.trackers[0], round.trackers[1]},
                                        round.referee.active_ticks});
            const int a = 2 * int(v3_uniform(rng, 9)) + (tick % 4 == 0 && game % 3 != 0);
            const int b = 2 * int(v3_uniform(rng, 9)) + (tick % 5 == 1 && game % 3 != 0);
            if (round.step(a, b, events).result.done) break;
        }
    }
    check(corpus.combat.size() == 320 && corpus.mixed.size() == 160, "incomplete stress corpus");
    return corpus;
}

bool stress(const Options& options, const Models& models, bool actual_models) {
    const auto frames = stress_frames();
    const auto cores = topology();
    check(cores.size() >= 2, "latency test needs a search core and a separate soak core");
    const auto core = std::find_if(cores.begin(), cores.end(), [&](const Core& c) {
        return options.cpu < 0 || std::find(c.cpus.begin(), c.cpus.end(), options.cpu) != c.cpus.end();
    });
    check(core != cores.end(), "requested CPU is outside the process affinity");
    const int cpu = options.cpu < 0 ? core->cpus[0] : options.cpu;
    const auto brand = cpu_brand();
    const bool target = brand.find("i9-13900HX") != std::string::npos && core->performance > 0 &&
        core->performance == cores.front().performance && cores.size() >= 17;
    if (options.certify) check(target && G4Net::has_avxvnni(), "certification needs an i9-13900HX P-core and AVX-VNNI");
    std::vector<int> soak_cpus;
    for (auto it = cores.rbegin(); it != cores.rend(); ++it)
        if (&*it != &*core) soak_cpus.push_back(it->cpus[0]);
    const Pin pin(cpu, true);
    std::cout << "Latency host=" << brand << " cpu=" << cpu << " core-class=" << core->performance
              << " available-physical-cores=" << cores.size() << " elevated-priority=" << pin.elevated()
              << " AVX-VNNI=" << G4Net::has_avxvnni() << '\n';
    std::atomic<int> ready{}, pin_errors{};
    std::atomic<std::uint64_t> burn_result{};
    std::vector<std::jthread> soak;
    for (int i = 0; i < 16; ++i) {
        soak.emplace_back([&, i](std::stop_token stop) {
            try {
                const Pin worker_pin(soak_cpus[i % soak_cpus.size()]);
                std::uint64_t seed = job_seed(70701, i);
                ++ready;
                while (!stop.stop_requested()) {
                    for (int n = 0; n < 4096; ++n) seed ^= std::rotl(seed * 0xd1342543de82ef95ULL, 17);
                    burn_result.fetch_xor(seed, std::memory_order_relaxed);
                }
            } catch (const std::exception&) {
                ++pin_errors;
                ++ready;
            }
        });
    }
    while (ready != 16) std::this_thread::yield();
    check(pin_errors == 0, "could not pin all soak workers");
    std::cout << "Soak threads=16 on logical CPUs";
    for (int i = 0; i < 16; ++i) std::cout << ' ' << soak_cpus[i % soak_cpus.size()];
    std::cout << "\nCorpus: 320 combat + 160 mixed snapshots, 80/20 schedule per mode\n";

    bool pass = true;
    for (bool asymmetric : {false, true}) {
        M2HConfig config;
        config.hysteresis = true;
        M2HSearcher searcher(*models.root, models.leaf(), config, asymmetric ? models.rollout.get() : nullptr,
                             models.qhead.get());
        M2HStats stats;
        stats.latency.reserve(options.frames);
        const auto one = [&](int i) {
            const auto& group = i % 5 ? frames.combat : frames.mixed;
            const auto& f = group[(std::uint64_t(i) * 137 + 127) % group.size()];
            const int seat = (i / 5) % 2;
            return searcher.choose(f.frame, *f.maze, f.trackers[seat], seat, f.ticks);
        };
        for (int i = 0; i < 48; ++i) valid_decision(one(i));
        searcher.reset();
        for (int i = 0; i < options.frames; ++i) {
            const auto d = one(i);
            valid_decision(d);
            stats.record(d);
        }
        std::cout << (asymmetric ? "Hydra + FastRoll" : "Hydra only") << ' ';
        print_stats(std::cout, stats);
        pass &= stats.over_20 == 0 && stats.completed[0] > 0;
    }
    for (auto& worker : soak) worker.request_stop();
    for (auto& worker : soak) worker.join();
    const bool conditions = actual_models && target && G4Net::has_avxvnni() &&
                            options.frames >= 5000 && models.root->hidden_dim() == 512;
    if (options.certify) check(conditions, "certification conditions were not met");
    std::cout << "Gate G3 latency certification: "
              << (conditions ? (pass ? "PASS" : "FAIL") : "NOT CERTIFIED (diagnostic run)") << '\n';
    return pass;
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    auto options = parse(argc, argv);
    TestFiles files;
    const bool actual_models = !options.model.weights.empty() && !options.model.rollout.empty();
    if (options.model.weights.empty()) {
        options.model.weights = files.make("hydra_fixture.v4net");
        fixture_net(options.model.weights, 512);
        std::cout << "Hydra: seeded architecture-matched fixture\n";
    } else std::cout << "Hydra: " << options.model.weights.string() << '\n';
    if (options.model.rollout.empty()) {
        options.model.rollout = files.make("fastroll_fixture.v4net");
        fixture_net(options.model.rollout, 256);
        std::cout << "FastRoll: seeded architecture-matched fixture\n";
    } else std::cout << "FastRoll: " << options.model.rollout.string() << '\n';
    if (options.model.qhead.empty()) {
        const auto net = load_net(options.model.weights, G4Quant::fp32);
        options.model.qhead = files.make("qhead_fixture.v4qmat");
        fixture_qhead(options.model.qhead, net->hidden_dim());
        std::cout << "Q-head: seeded architecture-matched fixture\n";
    }
    auto functional_weights = options.model;
    if (options.model.qhead == files.dir.path / "qhead_fixture.v4qmat") options.model.qhead.clear();
    prewarm_footprints();
    if (options.functional) {
        const Models models(functional_weights);
        witness_test(models);
        replay_test(models);
        process_tests(fs::absolute(argv[0]).parent_path(), functional_weights, models.root->hidden_dim(), files);
        stability_test(models, options.threads);
    }
    if (options.latency) {
        std::cout << "Latency Q-head: " << (options.model.qhead.empty() ? "disabled" : "enabled") << '\n';
        const Models models(options.model);
        if (!stress(options, models, actual_models)) return 1;
    }
    std::cout << "Gen 4 M2-H test suite: PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "g4_m2h_tests: " << error.what() << '\n';
    return 1;
}
