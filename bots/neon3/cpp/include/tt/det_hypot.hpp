#pragma once
// Tank Trouble V6-APEX Exact 0-ULP Correctly Rounded IEEE-754 hypot(x, y) & Shewchuk Expansion Primitives
// Shared standalone header included by both sim/include/tt/simulator.hpp (-DTT_V6_DET_MATH)
// and v6/cpp/include/v6/tt_det_math.hpp. Zero libm hypot/fma calls; 100% portable AVX2 / WASM SIMD128.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tt::det {

inline void two_sum(double a, double b, double& s, double& e) noexcept {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline void quick_two_sum(double a, double b, double& s, double& e) noexcept {
    s = a + b;
    e = b - (s - a);
}

inline void split_f64(double a, double& hi, double& lo) noexcept {
    constexpr double c = 134217729.0; // 2^27 + 1
    const double t = c * a;
    hi = t - (t - a);
    lo = a - hi;
}

inline void two_prod(double a, double b, double& p, double& e) noexcept {
    p = a * b;
    double ah, al, bh, bl;
    split_f64(a, ah, al);
    split_f64(b, bh, bl);
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// Shewchuk exact non-overlapping floating-point expansion sign test (zero rounding loss!).
// Returns -1 if exact sum < 0, 0 if exact sum == 0, +1 if exact sum > 0.
template <int N>
inline int exact_sum_sign(const double (&terms)[N]) noexcept {
    double exp_buf[N];
    int len = 0;
    for (int i = 0; i < N; ++i) {
        double q = terms[i];
        if (q == 0.0) continue;
        int w = 0;
        for (int j = 0; j < len; ++j) {
            double s, e;
            two_sum(q, exp_buf[j], s, e);
            q = s;
            if (e != 0.0) exp_buf[w++] = e;
        }
        if (q != 0.0) exp_buf[w++] = q;
        len = w;
    }
    if (len == 0) return 0;
    // In Shewchuk's non-overlapping expansion, the most significant non-zero component is exp_buf[len - 1]
    // and strictly determines the exact sign of the entire sum!
    return (exp_buf[len - 1] > 0.0) ? 1 : -1;
}

// Correctly rounded (0-ULP IEEE-754 RN-even) hypot(x, y) across ALL normal, midpoint, boundary,
// subnormal, and extreme-exponent inputs. Zero double-rounding on subnormals!
inline double hypot(double x, double y) noexcept {
    double ax = std::abs(x), ay = std::abs(y);
    if (std::isinf(ax) || std::isinf(ay)) return std::numeric_limits<double>::infinity();
    if (std::isnan(ax) || std::isnan(ay)) return std::numeric_limits<double>::quiet_NaN();
    if (ax < ay) std::swap(ax, ay);
    if (ay == 0.0) return ax;
    if (ax >= ay * 0x1.0p28) return ax; // ay^2 < 0.25 ulp(ax)^2 => exact sqrt < ax + 0.25 ulp(ax)

    // Power-of-2 scaling keeps a, b in [2^-400, 2^400] so Dekker split & squaring never overflow/underflow.
    double scale = 1.0, unscale = 1.0;
    const bool tiny = (ax < 0x1.0p-400);
    if (ax > 0x1.0p400) { scale = 0x1.0p-600; unscale = 0x1.0p600; }
    else if (tiny)      { scale = 0x1.0p600;  unscale = 0x1.0p-600; }
    const double a = ax * scale, b = ay * scale;

    double a2_hi, a2_lo, b2_hi, b2_lo;
    two_prod(a, a, a2_hi, a2_lo);
    two_prod(b, b, b2_hi, b2_lo);

    // Initial IEEE sqrt within 1 ULP of exact sqrt(a^2 + b^2)
    double s_hi, s_e;
    two_sum(a2_hi, b2_hi, s_hi, s_e);
    double r = std::sqrt(s_hi + (s_e + a2_lo + b2_lo));

    // Subnormal / subnormal-to-normal boundary path (eliminates double-rounding on * 2^-600!):
    // When ax < 2^-400 and r <= 2^-422 (so r * 2^-600 <= 2^-1022, the normal/subnormal boundary),
    // snap r_out = r * 2^-600 directly to FP64 subnormal grid (step 2^-1074, scaled step u = 2^-474).
    if (tiny && r <= 0x1.0p-422) {
        double r_out = r * unscale; // exact FP64 subnormal (or 2^-1022)
        for (int iter = 0; iter < 2; ++iter) {
            const double rs = r_out * scale; // exact normal multiple of 2^-474
            double r2_hi, r2_lo;
            two_prod(rs, rs, r2_hi, r2_lo);
            const double res_terms[6]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo};
            const int sgn = exact_sum_sign(res_terms);
            if (sgn == 0) return r_out;
            if (sgn > 0) {
                const double r_up_out = std::nextafter(r_out, std::numeric_limits<double>::infinity());
                const double u = (r_up_out * scale) - rs; // exact power of 2 (2^-474)
                const double ru = rs * u;
                const double q2 = 0.25 * u * u;
                const double cmp_terms[8]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo, -ru, -q2};
                const int cs = exact_sum_sign(cmp_terms);
                if (cs > 0 || (cs == 0 && (std::bit_cast<std::uint64_t>(r_out) & 1ULL))) {
                    r_out = r_up_out;
                    continue;
                }
                return r_out;
            } else {
                const double r_dn_out = std::nextafter(r_out, 0.0);
                const double u = rs - (r_dn_out * scale);
                const double ru = rs * u;
                const double q2 = 0.25 * u * u;
                const double cmp_terms[8]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo, ru, -q2};
                const int cs = exact_sum_sign(cmp_terms);
                if (cs < 0 || (cs == 0 && (std::bit_cast<std::uint64_t>(r_out) & 1ULL))) {
                    r_out = r_dn_out;
                    continue;
                }
                return r_out;
            }
        }
        return r_out;
    }

    // Normal path: exact 6-term residual sign & exact 8-term midpoint sign (0-ULP guaranteed!).
    // Note: max 2 iterations handles any rare case where initial sqrt was off by 1 ULP across power-of-2 boundary.
    for (int iter = 0; iter < 2; ++iter) {
        double r2_hi, r2_lo;
        two_prod(r, r, r2_hi, r2_lo);
        const double res_terms[6]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo};
        const int sgn = exact_sum_sign(res_terms);
        if (sgn == 0) break;
        if (sgn > 0) {
            const double r_up = std::nextafter(r, std::numeric_limits<double>::infinity());
            const double u = r_up - r;
            const double ru = r * u;           // exact (u is power of 2)
            const double q2 = 0.25 * u * u;    // exact (power of 2)
            const double cmp_terms[8]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo, -ru, -q2};
            const int cs = exact_sum_sign(cmp_terms);
            if (cs > 0 || (cs == 0 && (std::bit_cast<std::uint64_t>(r) & 1ULL))) {
                r = r_up;
                continue;
            }
            break;
        } else {
            const double r_dn = std::nextafter(r, 0.0);
            const double u = r - r_dn;
            const double ru = r * u;           // exact
            const double q2 = 0.25 * u * u;    // exact
            const double cmp_terms[8]{a2_hi, a2_lo, b2_hi, b2_lo, -r2_hi, -r2_lo, ru, -q2};
            const int cs = exact_sum_sign(cmp_terms);
            if (cs < 0 || (cs == 0 && (std::bit_cast<std::uint64_t>(r) & 1ULL))) {
                r = r_dn;
                continue;
            }
            break;
        }
    }
    return r * unscale;
}

} // namespace tt::det
