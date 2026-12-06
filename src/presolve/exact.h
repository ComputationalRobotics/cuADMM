/*

    presolve/exact.h

    Exact arithmetic for the presolve's certificates (a port of cuSKY's solver/cusky_sum.h): a sum of products of
    doubles held as a nonoverlapping expansion of long doubles, so that a + b + ... and a*b - c*d are decided without
    rounding. Used where the presolve claims an identity of the data (two constraint rows that are exact multiples of
    each other, the consistency of their right-hand sides): a claim is made only when it holds in exact arithmetic.

    The products are split exactly with fma (a*b = hi + lo); products below 2^-968 or overflowing are rescaled by
    their exponents first, so every finite product is represented exactly. The expansion needs a long double with a
    wider exponent range than double (x86-64 80-bit, aarch64 binary128): checked at compile time.

*/

#ifndef CUADMM_PRESOLVE_EXACT_H
#define CUADMM_PRESOLVE_EXACT_H

#include <cfloat>
#include <cmath>
#include <vector>

namespace cuadmm
{
namespace presolve
{

static_assert(LDBL_MAX_EXP >= 4000, "the exact sums need a long double with a wider exponent range than double");

/// @brief An exact sum of doubles and products of doubles (a nonoverlapping expansion).
class ExactSum
{
public:
    void add(double v) { add_ld(static_cast<long double>(v)); }

    /// @brief Adds a*b exactly (twice: 2*a*b).
    void add_product(double a, double b, bool twice = false)
    {
        if (a == 0.0 || b == 0.0)
            return;
        int shift = twice ? 1 : 0;
        double hi = a * b;
        if (!std::isfinite(hi) || std::fabs(hi) < 0x1p-968)
        {
            int ea = 0, eb = 0;
            a = std::frexp(a, &ea);
            b = std::frexp(b, &eb);
            shift += ea + eb;
            hi = a * b;
        }
        const double lo = std::fma(a, b, -hi);
        if (lo != 0.0)
            add_ld(std::ldexp(static_cast<long double>(lo), shift));
        add_ld(shift != 0 ? std::ldexp(static_cast<long double>(hi), shift) : static_cast<long double>(hi));
    }

    /// @brief The sign of the exact sum: -1, 0 or +1 (the largest component of a nonoverlapping expansion decides).
    int sign() const
    {
        for (std::size_t k = parts_.size(); k-- > 0;)
            if (parts_[k] != 0.0L)
                return parts_[k] > 0.0L ? 1 : -1;
        return 0;
    }

    bool is_zero() const { return sign() == 0; }

    /// @brief The sum rounded to long double (then to double by the caller).
    long double value() const
    {
        long double s = 0.0L;
        for (long double p : parts_)
            s += p;
        return s;
    }

    void clear() { parts_.clear(); }

private:
    // Shewchuk's grow-expansion with TwoSum (the components stay nonoverlapping, in increasing magnitude)
    void add_ld(long double v)
    {
        if (v == 0.0L)
            return;
        std::size_t out = 0;
        long double q = v;
        for (std::size_t k = 0; k < parts_.size(); k++)
        {
            const long double e = parts_[k];
            const long double s = q + e;
            const long double bv = s - q;
            const long double err = (q - (s - bv)) + (e - bv);
            q = s;
            if (err != 0.0L)
                parts_[out++] = err;
        }
        parts_.resize(out);
        parts_.push_back(q);
    }
    std::vector<long double> parts_;
};

/// @brief The sign of a*b - c*d, exactly.
inline int product_difference_sign(double a, double b, double c, double d)
{
    ExactSum s;
    s.add_product(a, b);
    s.add_product(-c, d);
    return s.sign();
}

/// @brief a*b == c*d exactly.
inline bool products_equal(double a, double b, double c, double d) { return product_difference_sign(a, b, c, d) == 0; }

} // namespace presolve
} // namespace cuadmm

#endif // CUADMM_PRESOLVE_EXACT_H
