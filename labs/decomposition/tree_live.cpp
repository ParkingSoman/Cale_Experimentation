// One eliminated channel. Keep indices stable so ancestry and reverse
// descendant lists always refer to the original channel numbers.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double ridge = 0.15;

// H is the regularized precision. The squared unregularized residual
// of the leave-one-out fit is 1/Hii - ridge * (H^2)ii/Hii^2.
// The ridge residual operator is contractive, so a parent signal of
// norm at most p can reduce the residual norm by at most p.
inline double cost(double h, double norm2, float energy, double p) {
    const double inv = 1.0 / h;
    const double q = inv - ridge * norm2 * inv * inv;
    const double residual = std::max(std::sqrt(std::max(q, 0.0)) - p, 0.0);
    return residual * residual * std::max(double(energy), 0.0);
}
}

extern "C" void live_bounds(std::size_t n, const double* h, const float* w,
                            const std::uint8_t* live, const double* penalty, double* out) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!live[i]) {
            out[i] = inf;
            continue;
        }
        const double* row = h + i*n;
        double norm2 = 0.0;
        #pragma clang loop vectorize(enable)
        for (std::size_t k = 0; k < n; ++k) {
            const double a = live[k] ? row[k] : 0.0;
            norm2 += a*a;
        }
        out[i] = cost(row[i], norm2, w[i*n+i], penalty[i]);
    }
}

extern "C" void live_update(std::size_t n, double* __restrict h, float* __restrict w,
                            std::uint8_t* __restrict live, const double* __restrict penalty,
                            std::size_t j, const double* __restrict f, double* __restrict out) {
    // Keep the original pivot rows available until every survivor has
    // consumed them. No matrix-sized temporary or per-call allocation.
    double* hj = h + n*j;
    float* wj = w + n*j;
    const double inv = 1.0 / hj[j];
    const double wjj = wj[j];
    live[j] = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double* hi = h + n*i;
        float* wi = w + n*i;
        if (!live[i]) {
            out[i] = inf;
            if (i != j) {
                std::fill_n(hi, n, 0.0);
                std::fill_n(wi, n, 0.0f);
            }
            continue;
        }
        const double ratio = hi[j]*inv, wij = wi[j], fi = f[i];
        double norm2 = 0.0;
        #pragma clang loop vectorize(enable)
        for (std::size_t k = 0; k < n; ++k) {
            const double a = live[k] ? hi[k] - ratio*hj[k] : 0.0;
            const double b = wi[k] + (fi*wj[k] + wij*f[k]) + wjj*(fi*f[k]);
            hi[k] = a;
            wi[k] = live[k] ? float(b) : 0.0f;
            norm2 += a*a;
        }
        out[i] = cost(hi[i], norm2, wi[i], penalty[i]);
    }
    std::fill_n(hj, n, 0.0);
    std::fill_n(wj, n, 0.0f);
}
