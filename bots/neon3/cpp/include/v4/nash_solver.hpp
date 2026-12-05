#pragma once

#include "schema.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace v4 {
using SearchClock = std::chrono::steady_clock;
using SearchDeadline = SearchClock::time_point;
using Strategy = std::array<double, NUM_ACTIONS>;

struct PayoffMatrix {
    int rows, cols;
    std::array<std::array<float, NUM_ACTIONS>, NUM_ACTIONS> q{};
};

struct NashSolution {
    Strategy sigma{}, tau{};
    double value = 0.0, dual_gap = std::numeric_limits<double>::infinity();
    double lower = -1.0, upper = 1.0;
    int iterations = 0;
    bool used_simplex = false;
};

inline constexpr double NASH_GAP = 1e-3;

namespace detail {
inline void measure_nash(const PayoffMatrix& matrix, NashSolution& result) {
    result.lower = 1.0;
    result.upper = -1.0;
    result.value = 0.0;
    Strategy columns{};
    for (int i = 0; i < matrix.rows; ++i) {
        double row = 0.0;
        for (int j = 0; j < matrix.cols; ++j) {
            row += matrix.q[i][j] * result.tau[j];
            columns[j] += result.sigma[i] * matrix.q[i][j];
        }
        result.upper = std::max(result.upper, row);
        result.value += result.sigma[i] * row;
    }
    for (int j = 0; j < matrix.cols; ++j)
        result.lower = std::min(result.lower, columns[j]);
    result.dual_gap = std::max(0.0, result.upper - result.lower);
}

inline void regret_policy(const Strategy& regret, Strategy& policy, int size) {
    const double sum = std::accumulate(regret.begin(), regret.begin() + size, 0.0);
    if (sum == 0.0) {
        std::fill_n(policy.begin(), size, 1.0 / size);
        return;
    }
    const double inverse = 1.0 / sum;
    for (int i = 0; i < size; ++i) policy[i] = regret[i] * inverse;
}

// RM+ has a finite iteration cap, so certify difficult games with the matrix LP.
// Shift Q positive: max sum(y), (Q+2)y <= 1, y >= 0. The shadow prices
// give the other player's weights. Both vectors normalize to simplexes.
inline bool refine_nash(const PayoffMatrix& matrix, NashSolution& result,
                        SearchDeadline deadline) {
    constexpr int limit = NUM_ACTIONS;
    std::array<std::array<double, 2 * limit + 1>, limit + 1> tableau{};
    std::array<int, limit> basis{};
    const int m = matrix.rows, n = matrix.cols, rhs = m + n;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) tableau[i][j] = matrix.q[i][j] + 2.0;
        basis[i] = n + i;
        tableau[i][n + i] = tableau[i][rhs] = 1.0;
    }
    std::fill_n(tableau[m].begin(), n, -1.0);

    constexpr double epsilon = 1e-10;
    for (int pivot_count = 0; pivot_count < 1024; ++pivot_count) {
        if (SearchClock::now() >= deadline) return false;
        // Bland's rule gives deterministic choices and prevents cycling.
        int entering = 0;
        while (entering < rhs && tableau[m][entering] >= -epsilon) ++entering;
        if (entering == rhs) {
            NashSolution candidate{};
            candidate.iterations = result.iterations;
            candidate.used_simplex = true;
            for (int i = 0; i < m; ++i) {
                candidate.sigma[i] = std::max(0.0, tableau[m][n + i]);
                if (basis[i] < n)
                    candidate.tau[basis[i]] = std::max(0.0, tableau[i][rhs]);
            }
            const double sum_sigma = std::accumulate(candidate.sigma.begin(), candidate.sigma.end(), 0.0);
            const double sum_tau = std::accumulate(candidate.tau.begin(), candidate.tau.end(), 0.0);
            if (sum_sigma <= 0.0 || sum_tau <= 0.0) return false;
            for (int i = 0; i < m; ++i) candidate.sigma[i] /= sum_sigma;
            for (int j = 0; j < n; ++j) candidate.tau[j] /= sum_tau;
            measure_nash(matrix, candidate);
            if (candidate.dual_gap < result.dual_gap) result = candidate;
            return true;
        }
        int leaving = -1;
        double ratio = std::numeric_limits<double>::infinity();
        for (int i = 0; i < m; ++i) {
            if (tableau[i][entering] <= epsilon) continue;
            const double next = tableau[i][rhs] / tableau[i][entering];
            if (leaving < 0 || next < ratio - epsilon ||
                (std::abs(next - ratio) <= epsilon && basis[i] < basis[leaving])) {
                leaving = i;
                ratio = next;
            }
        }
        if (leaving < 0) return false;
        basis[leaving] = entering;
        const double inverse = 1.0 / tableau[leaving][entering];
        for (int j = 0; j <= rhs; ++j) tableau[leaving][j] *= inverse;
        tableau[leaving][entering] = 1.0;
        for (int i = 0; i <= m; ++i) {
            if (i == leaving) continue;
            const double factor = tableau[i][entering];
            for (int j = 0; j <= rhs; ++j) tableau[i][j] -= factor * tableau[leaving][j];
            tableau[i][entering] = 0.0;
        }
    }
    return false;
}
} // namespace detail

inline NashSolution solve_nash(const PayoffMatrix& matrix,
                               SearchDeadline deadline = SearchDeadline::max()) {
    Strategy row_regret{}, col_regret{}, row_sum{}, col_sum{}, sigma{}, tau{};
    const int m = matrix.rows, n = matrix.cols;
    std::fill_n(tau.begin(), n, 1.0 / n);
    NashSolution result{};
    for (int t = 1; t <= 400; ++t) {
        detail::regret_policy(row_regret, sigma, m);
        Strategy columns{};
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) columns[j] += sigma[i] * matrix.q[i][j];
        double value = 0.0;
        for (int j = 0; j < n; ++j) value += columns[j] * tau[j];
        for (int j = 0; j < n; ++j)
            col_regret[j] = std::max(0.0, col_regret[j] + (value - columns[j]));

        // The row update sees the newly updated column policy.
        detail::regret_policy(col_regret, tau, n);
        Strategy rows{};
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) rows[i] += matrix.q[i][j] * tau[j];
        value = 0.0;
        for (int i = 0; i < m; ++i) value += sigma[i] * rows[i];
        for (int i = 0; i < m; ++i)
            row_regret[i] = std::max(0.0, row_regret[i] + (rows[i] - value));
        for (int i = 0; i < m; ++i) row_sum[i] += t * sigma[i];
        for (int j = 0; j < n; ++j) col_sum[j] += t * tau[j];

        if (t != 1 && t % 8 != 0) continue;
        const double inverse_weight = 2.0 / (t * (t + 1));
        for (int i = 0; i < m; ++i) result.sigma[i] = row_sum[i] * inverse_weight;
        for (int j = 0; j < n; ++j) result.tau[j] = col_sum[j] * inverse_weight;
        result.iterations = t;
        detail::measure_nash(matrix, result);
        if (result.dual_gap < NASH_GAP || SearchClock::now() >= deadline) return result;
    }
    detail::refine_nash(matrix, result, deadline);
    return result;
}

// u is a uniform number in [0,1). Zero probability actions are never drawn.
inline int sample_strategy(const Strategy& strategy, int count, double u) {
    int last_supported = 0;
    for (int i = 0; i < count; ++i) {
        if (strategy[i] <= 0.0) continue;
        last_supported = i;
        if (u < strategy[i]) return i;
        u -= strategy[i];
    }
    return last_supported;
}

template<class Random64>
inline int sample_strategy(const Strategy& strategy, int count, Random64& random) {
    const double unit = static_cast<double>(random() >> 11) * 0x1p-53;
    return sample_strategy(strategy, count, unit);
}
} // namespace v4
