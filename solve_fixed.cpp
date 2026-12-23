// PC-012168 (Revision 1): Fixed 3D O(4) x Z_2 Scalar EFT Lattice Solver
//
// Fixes applied relative to the original audited solve.cpp (kept unmodified):
//   1. Exact 2-loop logarithmic sunset MS-bar -> lattice mass counterterms with
//      POSITIVE sign and zeta = 0.08849(1) (arXiv:2405.01191 Eqs. (25)-(26),(29);
//      hep-lat/9504001 preprint Eq. (32) [i1] and Eq. (69) [d32]).
//   2. Detailed-balance fix: singlet Metropolis step uses cur_p2 (the actual
//      post-Higgs-step squared norm), NOT the unconditionally proposed new_p2.
//   3. Continuum-finite UV-subtracted physical order parameter:
//        M = (<|Phi_hat|^2> - N_H*Sigma/(4*pi))/(a*T_sim)
//          - (<s_hat^2>     -     Sigma/(4*pi))/(a*T_sim)
//          -> (<|Phi|^2>_MSbar - <s^2>_MSbar)/T_sim as a -> 0,
//      with wide symmetric bounds [-3.0, +3.6] (66 bins) preventing clamping.
//   4. Independent Higgs/singlet adaptive step-size tuning (retained into all
//      subsequent stages), parallel Umbrella Sampling + log-space WHAM + gentle
//      Berg multicanonical refinement (then FROZEN weights for exact detailed
//      balance in production), 2 O(4) overrelaxation sweeps, and global Z_2 flip.
//   5. Complete fixed-a Ferrenberg-Swendsen reweighting and exact 5-term
//      Clausius-Clapeyron latent heat (retaining all three quartic d(lam_i)/dT
//      terms and counterterm T-derivatives at mu_3 = T, fixing both the omitted
//      quartic terms AND the 1/Tc^3 dimensional bug on solve.cpp line 756),
//      verified against finite-difference d(ln P_h - ln P_s)/dT, and reported
//      in the standard trace-anomaly convention alpha_theta = L/(4*rho_rad).
//   6. No silent T_c fallback to T_sim: fails explicitly with bracket_found=false.
//   7. Nucleating two-step benchmark (lambda_hs=0.45, lambda_s=0.50, T_c_tree=115 GeV)
//      across L=8x8x16, 10x10x20, 12x12x24, 16x16x32 (aT=1/3) and 12x12x24 (aT=1/4),
//      plus controlled single-bug ablations (buggy sunset and buggy line-529 new_p2).
//
// Open relative to full PC-012168: pure O(4) x Z_2 scalar EFT (no SU(2)_L x U(1)_Y
// gauge fields or A_0/B_0 temporal scalars, no 2-loop DR matching, no dim-6
// operators, and no real-time dynamical nucleation prefactor).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
// Watson integral Sigma and 2-loop sunset constant zeta (arXiv:2405.01191 Eq. (29))
constexpr double SIGMA_WATSON = 3.17591153562522;
constexpr double SIGMA_OVER_4PI = SIGMA_WATSON / (4.0 * PI);
constexpr double ZETA_LAT = 0.08849;
constexpr double N_H = 4.0;

// Standard Model 4D inputs
constexpr double V_EW = 246.22;
constexpr double M_H = 125.1;
constexpr double LAMBDA_H_4D = (M_H * M_H) / (2.0 * V_EW * V_EW);
constexpr double G_SU2 = 0.652;
constexpr double GP_U1 = 0.357;
constexpr double Y_TOP = 0.993;
constexpr double G_STAR = 107.75;
constexpr double S3_OVER_T_NUC = 140.0;

// Deterministic PRNG: xoshiro256** seeded via splitmix64
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline double uniform_sym() { return 2.0 * uniform() - 1.0; }
};

static inline double logsumexp(double a, double b) {
    constexpr double ni = -std::numeric_limits<double>::infinity();
    if (a == ni) return b;
    if (b == ni) return a;
    return (a > b) ? (a + std::log1p(std::exp(b - a))) : (b + std::log1p(std::exp(a - b)));
}

struct BenchmarkParams {
    std::string label;
    double lambda_h_4d, lambda_s_4d, lambda_hs_4d;
    double mu_h_sq, mu_s_sq, c_h, c_s;
    double T_c_tree, m_s_phys_T0, d_EW_ratio_T0;
    int Lx, Ly, Lz;
    double aT;
    int n_chains, n_umb_eq, n_umb_sw, n_muca_rounds, n_muca_sw, n_eq, n_prod, stride;
    uint64_t seed_base;
};

struct EFT3DParams {
    double T, a;
    double m_h3_sq, m_s3_sq, lam_h3, lam_s3, lam_hs3;
    double m_h_hat_sq, m_s_hat_sq, m_h_hat_sq_buggy, m_s_hat_sq_buggy;
    double lam_h_hat, lam_s_hat, lam_hs_hat;
    double dm_h_hat_sq_dT, dm_s_hat_sq_dT, dlam_h_hat_dT, dlam_s_hat_dT, dlam_hs_hat_dT;
    double dm_h3_sq_dT, dm_s3_sq_dT;
};

EFT3DParams compute_eft3d(const BenchmarkParams& bp, double T, double a_fixed, bool buggy_sunset = false) {
    EFT3DParams p{};
    p.T = T; p.a = a_fixed;
    p.m_h3_sq = bp.mu_h_sq + bp.c_h * T * T;
    p.m_s3_sq = bp.mu_s_sq + bp.c_s * T * T;
    p.dm_h3_sq_dT = 2.0 * bp.c_h * T;
    p.dm_s3_sq_dT = 2.0 * bp.c_s * T;
    p.lam_h3 = bp.lambda_h_4d * T;
    p.lam_s3 = bp.lambda_s_4d * T;
    p.lam_hs3 = bp.lambda_hs_4d * T;

    const double inv_16pi2 = 1.0 / (16.0 * PI * PI);
    const double c1_h = (N_H + 2.0) * bp.lambda_h_4d + bp.lambda_hs_4d;
    const double c1_s = 3.0 * bp.lambda_s_4d + N_H * bp.lambda_hs_4d;
    const double c2_h = 2.0 * (N_H + 2.0) * bp.lambda_h_4d * bp.lambda_h_4d + 2.0 * bp.lambda_hs_4d * bp.lambda_hs_4d;
    const double c2_s = 6.0 * bp.lambda_s_4d * bp.lambda_s_4d + 2.0 * N_H * bp.lambda_hs_4d * bp.lambda_hs_4d;

    const double log_ex = std::log(6.0 / (a_fixed * T)) + ZETA_LAT;
    const double log_bg = std::log(6.0 / (a_fixed * T));
    const double dm_h_lin = -(SIGMA_OVER_4PI / a_fixed) * c1_h * T;
    const double dm_s_lin = -(SIGMA_OVER_4PI / a_fixed) * c1_s * T;
    const double m_h0_ex = p.m_h3_sq + dm_h_lin + c2_h * T * T * inv_16pi2 * log_ex;
    const double m_s0_ex = p.m_s3_sq + dm_s_lin + c2_s * T * T * inv_16pi2 * log_ex;
    const double m_h0_bg = p.m_h3_sq + dm_h_lin - c2_h * T * T * inv_16pi2 * log_bg;
    const double m_s0_bg = p.m_s3_sq + dm_s_lin - c2_s * T * T * inv_16pi2 * log_bg;

    const double a2 = a_fixed * a_fixed;
    p.m_h_hat_sq = a2 * (buggy_sunset ? m_h0_bg : m_h0_ex);
    p.m_s_hat_sq = a2 * (buggy_sunset ? m_s0_bg : m_s0_ex);
    p.m_h_hat_sq_buggy = a2 * m_h0_bg;
    p.m_s_hat_sq_buggy = a2 * m_s0_bg;
    p.lam_h_hat = a_fixed * p.lam_h3;
    p.lam_s_hat = a_fixed * p.lam_s3;
    p.lam_hs_hat = a_fixed * p.lam_hs3;

    const double sgn = buggy_sunset ? -1.0 : 1.0;
    const double zuse = buggy_sunset ? 0.0 : ZETA_LAT;
    const double dlog_fac = 2.0 * (std::log(6.0 / (a_fixed * T)) + zuse) - 1.0;
    p.dm_h_hat_sq_dT = a2 * (2.0 * bp.c_h * T - (SIGMA_OVER_4PI / a_fixed) * c1_h + sgn * c2_h * T * inv_16pi2 * dlog_fac);
    p.dm_s_hat_sq_dT = a2 * (2.0 * bp.c_s * T - (SIGMA_OVER_4PI / a_fixed) * c1_s + sgn * c2_s * T * inv_16pi2 * dlog_fac);
    p.dlam_h_hat_dT = a_fixed * bp.lambda_h_4d;
    p.dlam_s_hat_dT = a_fixed * bp.lambda_s_4d;
    p.dlam_hs_hat_dT = a_fixed * bp.lambda_hs_4d;
    return p;
}

static inline double I_ms(double m2) { return (m2 > 0.0) ? (-std::sqrt(m2) / (4.0 * PI)) : 0.0; }
static inline double H_ms(double m1, double m2, double m3, double mu3) {
    const double s = (m1 > 0 ? std::sqrt(m1) : 0.0) + (m2 > 0 ? std::sqrt(m2) : 0.0) + (m3 > 0 ? std::sqrt(m3) : 0.0);
    return (s > 0.0) ? ((std::log(mu3 / s) + 0.5) / (16.0 * PI * PI)) : 0.0;
}

double V3_axis(const BenchmarkParams& bp, double T, double x, bool is_higgs, int order) {
    const double mu3 = T;
    const double lh3 = bp.lambda_h_4d * T, ls3 = bp.lambda_s_4d * T, lhs3 = bp.lambda_hs_4d * T;
    const double mh2 = bp.mu_h_sq + bp.c_h * T * T, ms2 = bp.mu_s_sq + bp.c_s * T * T;
    std::array<double, 5> m2{};
    double V0 = 0.0;
    if (is_higgs) {
        V0 = 0.5 * mh2 * x * x + 0.25 * lh3 * x * x * x * x;
        m2 = {mh2 + 3 * lh3 * x * x, mh2 + lh3 * x * x, mh2 + lh3 * x * x, mh2 + lh3 * x * x, ms2 + lhs3 * x * x};
    } else {
        V0 = 0.5 * ms2 * x * x + 0.25 * ls3 * x * x * x * x;
        m2 = {ms2 + 3 * ls3 * x * x, mh2 + lhs3 * x * x, mh2 + lhs3 * x * x, mh2 + lhs3 * x * x, mh2 + lhs3 * x * x};
    }
    if (order == 0) return V0;
    double V1 = 0.0;
    for (double mm : m2) if (mm > 0.0) V1 -= std::pow(mm, 1.5) / (12.0 * PI);
    if (order == 1) return V0 + V1;

    std::array<double, 5> Iv{};
    for (int a = 0; a < 5; ++a) Iv[a] = I_ms(m2[a]);
    double V2_f = 0.0;
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b) {
            double g = 0.0;
            if (is_higgs) g = (a == b) ? (a < 4 ? 6 * lh3 : 6 * ls3) : (a < 4 && b < 4 ? 2 * lh3 : 2 * lhs3);
            else          g = (a == b) ? (a == 0 ? 6 * ls3 : 6 * lh3) : (a > 0 && b > 0 ? 2 * lh3 : 2 * lhs3);
            V2_f += 0.125 * g * Iv[a] * Iv[b];
        }
    double V2_s = 0.0;
    if (is_higgs) {
        V2_s = -(1.0 / 12.0) * (std::pow(6 * lh3 * x, 2) * H_ms(m2[0], m2[0], m2[0], mu3)
             + 9.0 * std::pow(2 * lh3 * x, 2) * H_ms(m2[0], m2[1], m2[1], mu3)
             + 3.0 * std::pow(2 * lhs3 * x, 2) * H_ms(m2[0], m2[4], m2[4], mu3));
    } else {
        V2_s = -(1.0 / 12.0) * (std::pow(6 * ls3 * x, 2) * H_ms(m2[0], m2[0], m2[0], mu3)
             + 12.0 * std::pow(2 * lhs3 * x, 2) * H_ms(m2[0], m2[1], m2[1], mu3));
    }
    return V0 + V1 + V2_f + V2_s;
}

double V3_1loop_2d(const BenchmarkParams& bp, double T, double phi, double s) {
    const double lh3 = bp.lambda_h_4d * T, ls3 = bp.lambda_s_4d * T, lhs3 = bp.lambda_hs_4d * T;
    const double mh2 = bp.mu_h_sq + bp.c_h * T * T, ms2 = bp.mu_s_sq + bp.c_s * T * T;
    const double p2 = phi * phi, s2 = s * s;
    const double V0 = 0.5 * mh2 * p2 + 0.25 * lh3 * p2 * p2 + 0.5 * ms2 * s2 + 0.25 * ls3 * s2 * s2 + 0.5 * lhs3 * p2 * s2;
    auto cw = [](double m2) { return m2 > 0.0 ? (-std::pow(m2, 1.5) / (12.0 * PI)) : 0.0; };
    const double A = mh2 + 3 * lh3 * p2 + lhs3 * s2, B = ms2 + 3 * ls3 * s2 + lhs3 * p2, C = 2 * lhs3 * phi * s;
    const double disc = std::sqrt((A - B) * (A - B) + 4 * C * C);
    return V0 + 3 * cw(mh2 + lh3 * p2 + lhs3 * s2) + cw(0.5 * (A + B + disc)) + cw(0.5 * (A + B - disc));
}

std::pair<double, double> find_axis_min(const BenchmarkParams& bp, double T, bool is_higgs, int order) {
    const double m2 = is_higgs ? (bp.mu_h_sq + bp.c_h * T * T) : (bp.mu_s_sq + bp.c_s * T * T);
    const double lam = (is_higgs ? bp.lambda_h_4d : bp.lambda_s_4d) * T;
    const double hi = 2.5 * std::sqrt(std::max(1.0, -m2) / lam);
    int bi = 0; double bv = 1e300;
    for (int i = 0; i <= 120; ++i) {
        const double v = V3_axis(bp, T, hi * (i / 120.0), is_higgs, order);
        if (v < bv) { bv = v; bi = i; }
    }
    double a = hi * (std::max(0, bi - 2) / 120.0), b = hi * (std::min(120, bi + 2) / 120.0);
    constexpr double gr = 0.6180339887498949;
    double c = b - gr * (b - a), d = a + gr * (b - a);
    double fc = V3_axis(bp, T, c, is_higgs, order), fd = V3_axis(bp, T, d, is_higgs, order);
    for (int it = 0; it < 70; ++it) {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = V3_axis(bp, T, c, is_higgs, order); }
        else         { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = V3_axis(bp, T, d, is_higgs, order); }
    }
    const double xm = 0.5 * (a + b);
    return {xm, V3_axis(bp, T, xm, is_higgs, order)};
}

double sigma_1loop_path(const BenchmarkParams& bp, double T, double pm, double sm, double Veq) {
    double best = 1e300;
    for (int ir = 0; ir <= 20; ++ir) {
        const double ar = 0.35 + 0.05 * ir;
        double sig = 0.0, pp = pm, ps = 0.0;
        for (int i = 1; i <= 400; ++i) {
            const double th = (0.5 * PI) * (i / 400.0);
            const double r = 1.0 + (ar - 1.0) * std::sin(2.0 * th);
            const double ph = pm * r * std::cos(th), sv = sm * r * std::sin(th);
            const double ds = std::hypot(ph - pp, sv - ps);
            const double dV = std::max(0.0, V3_1loop_2d(bp, T, 0.5 * (ph + pp), 0.5 * (sv + ps)) - Veq);
            sig += std::sqrt(2.0 * dV) * ds;
            pp = ph; ps = sv;
        }
        if (sig > 0.0 && sig < best) best = sig;
    }
    return best;
}

struct PertResult {
    bool valid = false;
    double T_c = 0, phi_c_over_T = 0, s_c_over_T = 0, L_over_T4 = 0, alpha_theta = 0;
    double sigma_over_T3 = 0, min_S3_over_T = 0, T_n = 0, beta_over_H = 0;
};

PertResult solve_pert(const BenchmarkParams& bp, int order) {
    PertResult res{};
    auto dv = [&](double T) { return find_axis_min(bp, T, true, order).second - find_axis_min(bp, T, false, order).second; };
    double T_lo = 0, T_hi = 0, f_lo = 0; bool found = false;
    for (int i = 0; i <= 40; ++i) {
        const double T = bp.T_c_tree * (0.50 + 0.65 * (i / 40.0));
        const double f = dv(T);
        if (i > 0 && f_lo * f <= 0.0) { T_lo = bp.T_c_tree * (0.50 + 0.65 * ((i - 1) / 40.0)); T_hi = T; found = true; break; }
        f_lo = f;
    }
    if (!found) return res;
    for (int it = 0; it < 60; ++it) {
        const double m = 0.5 * (T_lo + T_hi), fm = dv(m);
        if (f_lo * fm <= 0.0) T_hi = m; else { T_lo = m; f_lo = fm; }
    }
    const double Tc = 0.5 * (T_lo + T_hi);
    const auto mh = find_axis_min(bp, Tc, true, order), ms = find_axis_min(bp, Tc, false, order);
    const double dT = 0.001 * Tc;
    const double L_T4 = ((dv(Tc + dT) - dv(Tc - dT)) / (2.0 * dT)) / (Tc * Tc);
    const double rho_r = (PI * PI / 30.0) * G_STAR;
    res.valid = true; res.T_c = Tc;
    res.phi_c_over_T = mh.first / std::sqrt(Tc); res.s_c_over_T = ms.first / std::sqrt(Tc);
    res.L_over_T4 = L_T4; res.alpha_theta = L_T4 / (4.0 * rho_r);
    if (order == 1) {
        res.sigma_over_T3 = sigma_1loop_path(bp, Tc, mh.first, ms.first, 0.5 * (mh.second + ms.second)) / (Tc * Tc);
        auto s3t = [&](double T) {
            const auto h = find_axis_min(bp, T, true, 1), s = find_axis_min(bp, T, false, 1);
            const double d = h.second - s.second;
            if (d >= 0.0) return 1e30;
            const double sg = sigma_1loop_path(bp, T, h.first, s.first, 0.5 * (h.second + s.second));
            return (16.0 * PI * sg * sg * sg) / (3.0 * d * d);
        };
        double ms3 = 1e30, pT = 0.995 * Tc, pv = s3t(pT);
        for (int i = 1; i <= 120; ++i) {
            const double T = Tc * (0.995 - 0.55 * (i / 120.0)), v = s3t(T);
            ms3 = std::min(ms3, v);
            if (res.T_n == 0.0 && pv > S3_OVER_T_NUC && v <= S3_OVER_T_NUC) {
                double a = T, b = pT;
                for (int it = 0; it < 36; ++it) { const double m = 0.5 * (a + b); if (s3t(m) <= S3_OVER_T_NUC) a = m; else b = m; }
                res.T_n = 0.5 * (a + b);
                const double eps = 0.001 * res.T_n;
                res.beta_over_H = res.T_n * (s3t(res.T_n + eps) - s3t(res.T_n - eps)) / (2.0 * eps);
            }
            pT = T; pv = v;
        }
        res.min_S3_over_T = ms3;
    }
    return res;
}

struct DBResult { double stat_res, bias_s2_pct, bias_p2_pct; };

DBResult check_db_16state(bool buggy_new_p2) {
    const std::array<double, 4> vals = {-1.5, -0.5, 0.5, 1.5};
    constexpr int N = 4, S = 16;
    constexpr double mh2 = -0.5, ms2 = -0.5, lh = 0.5, ls = 0.5, lhs = 1.6;
    auto act = [](double p, double sv) {
        const double p2 = p * p, s2 = sv * sv;
        return 0.5 * mh2 * p2 + 0.25 * lh * p2 * p2 + 0.5 * ms2 * s2 + 0.25 * ls * s2 * s2 + 0.5 * lhs * p2 * s2;
    };
    auto idx = [](int i, int j) { return i * N + j; };
    std::array<double, S> pi{}; double Z = 0;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) { pi[idx(i, j)] = std::exp(-act(vals[i], vals[j])); Z += pi[idx(i, j)]; }
    for (double& x : pi) x /= Z;
    std::array<std::array<double, S>, S> K{};
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        const int in = idx(i, j); const double po = vals[i], so = vals[j];
        for (int dp : {-1, 1}) {
            const int ni = (i + dp >= 0 && i + dp < N) ? i + dp : i;
            const double pn = vals[ni], dSp = act(pn, so) - act(po, so), ap = dSp <= 0 ? 1.0 : std::exp(-dSp);
            for (int ds : {-1, 1}) {
                const int nj = (j + ds >= 0 && j + ds < N) ? j + ds : j;
                const double sn = vals[nj], dSs = act(pn, sn) - act(pn, so), as = dSs <= 0 ? 1.0 : std::exp(-dSs);
                K[in][idx(ni, nj)] += 0.25 * ap * as; K[in][idx(ni, j)] += 0.25 * ap * (1 - as);
            }
            const double pfs = buggy_new_p2 ? pn : po;
            for (int ds : {-1, 1}) {
                const int nj = (j + ds >= 0 && j + ds < N) ? j + ds : j;
                const double sn = vals[nj], dSs = act(pfs, sn) - act(pfs, so), as = dSs <= 0 ? 1.0 : std::exp(-dSs);
                K[in][idx(i, nj)] += 0.25 * (1 - ap) * as; K[in][idx(i, j)] += 0.25 * (1 - ap) * (1 - as);
            }
        }
    }
    double max_res = 0;
    for (int c = 0; c < S; ++c) { double v = 0; for (int r = 0; r < S; ++r) v += pi[r] * K[r][c]; max_res = std::max(max_res, std::abs(v - pi[c])); }
    auto dist = pi;
    for (int it = 0; it < 400; ++it) {
        std::array<double, S> nxt{};
        for (int r = 0; r < S; ++r) for (int c = 0; c < S; ++c) nxt[c] += dist[r] * K[r][c];
        dist = nxt;
    }
    double ep = 0, sp = 0, es = 0, ss = 0;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        const int id = idx(i, j);
        ep += pi[id] * vals[i] * vals[i]; sp += dist[id] * vals[i] * vals[i];
        es += pi[id] * vals[j] * vals[j]; ss += dist[id] * vals[j] * vals[j];
    }
    return {max_res, (ss - es) / es * 100.0, (sp - ep) / ep * 100.0};
}

struct Lattice {
    int Lx, Ly, Lz, V;
    std::vector<double> phi, s;
    std::vector<int> xm, xp, ym, yp, zm, zp;
    double Oh = 0, Os = 0, Ohh = 0, Oss = 0, Ohs = 0;

    Lattice(int lx, int ly, int lz) : Lx(lx), Ly(ly), Lz(lz), V(lx * ly * lz),
        phi(4 * V, 0.0), s(V, 0.0), xm(V), xp(V), ym(V), yp(V), zm(V), zp(V) {
        auto id = [&](int x, int y, int z) {
            return (((x + Lx) % Lx) * Ly + (y + Ly) % Ly) * Lz + (z + Lz) % Lz;
        };
        for (int x = 0; x < Lx; ++x) for (int y = 0; y < Ly; ++y) for (int z = 0; z < Lz; ++z) {
            const int i = id(x, y, z);
            xm[i] = id(x - 1, y, z); xp[i] = id(x + 1, y, z);
            ym[i] = id(x, y - 1, z); yp[i] = id(x, y + 1, z);
            zm[i] = id(x, y, z - 1); zp[i] = id(x, y, z + 1);
        }
    }
    void init_phase(int mode, double phi0, double s0, Rng& rng) {
        for (int x = 0; x < Lx; ++x) for (int y = 0; y < Ly; ++y) for (int z = 0; z < Lz; ++z) {
            const int i = (x * Ly + y) * Lz + z;
            const bool ih = (mode == 1) || (mode == 0 && z < Lz / 2);
            if (ih) {
                phi[4 * i] = phi0 + 0.05 * rng.uniform_sym();
                for (int c = 1; c < 4; ++c) phi[4 * i + c] = 0.05 * rng.uniform_sym();
                s[i] = 0.05 * rng.uniform_sym();
            } else {
                for (int c = 0; c < 4; ++c) phi[4 * i + c] = 0.05 * rng.uniform_sym();
                s[i] = s0 + 0.05 * rng.uniform_sym();
            }
        }
        recompute_ops();
    }
    void recompute_ops() {
        double oh = 0, os = 0, ohh = 0, oss = 0, ohs = 0;
        for (int i = 0; i < V; ++i) {
            const int i4 = 4 * i;
            const double p2 = phi[i4]*phi[i4] + phi[i4+1]*phi[i4+1] + phi[i4+2]*phi[i4+2] + phi[i4+3]*phi[i4+3];
            const double s2 = s[i]*s[i];
            oh += p2; os += s2; ohh += p2*p2; oss += s2*s2; ohs += p2*s2;
        }
        Oh = oh; Os = os; Ohh = ohh; Oss = oss; Ohs = ohs;
    }
};

struct MucaBins {
    int n_bins;
    double m_min, m_max, dm;
    std::vector<double> eta;
    MucaBins(int nb, double lo, double hi) : n_bins(nb), m_min(lo), m_max(hi), dm((hi - lo) / nb), eta(nb, 0.0) {}
    inline int bin_of(double m) const { return std::clamp(int((m - m_min) / dm), 0, n_bins - 1); }
    inline double center(int b) const { return m_min + (b + 0.5) * dm; }
};

inline double mc_sweep(Lattice& lat, const EFT3DParams& p, double aT_sim, const MucaBins* muca,
                       double step_phi, double step_s, Rng& rng,
                       double* acc_phi_out, double* acc_s_out, bool buggy_new_p2 = false) {
    const int V = lat.V;
    const double inv_VaT = 1.0 / (double(V) * aT_sim);
    const double tad_h = N_H * SIGMA_OVER_4PI, tad_s = SIGMA_OVER_4PI;
    const double mh2 = p.m_h_hat_sq, ms2 = p.m_s_hat_sq;
    const double lh = p.lam_h_hat, ls = p.lam_s_hat, lhs = p.lam_hs_hat;
    double m_cur = (lat.Oh / double(V) - tad_h) / aT_sim - (lat.Os / double(V) - tad_s) / aT_sim;
    int b_cur = muca ? muca->bin_of(m_cur) : 0;
    uint64_t ap = 0, as = 0;

    for (int i = 0; i < V; ++i) {
        const int i4 = 4 * i;
        const int n0 = lat.xm[i], n1 = lat.xp[i], n2 = lat.ym[i], n3 = lat.yp[i], n4 = lat.zm[i], n5 = lat.zp[i];
        const double p0 = lat.phi[i4], p1 = lat.phi[i4+1], p2 = lat.phi[i4+2], p3 = lat.phi[i4+3];
        const double op2 = p0*p0 + p1*p1 + p2*p2 + p3*p3;
        const double sv = lat.s[i], s2 = sv * sv;

        const double np0 = p0 + step_phi * rng.uniform_sym(), np1 = p1 + step_phi * rng.uniform_sym();
        const double np2 = p2 + step_phi * rng.uniform_sym(), np3 = p3 + step_phi * rng.uniform_sym();
        const double np2s = np0*np0 + np1*np1 + np2*np2 + np3*np3, dp2 = np2s - op2;

        const double nb0 = lat.phi[4*n0]   + lat.phi[4*n1]   + lat.phi[4*n2]   + lat.phi[4*n3]   + lat.phi[4*n4]   + lat.phi[4*n5];
        const double nb1 = lat.phi[4*n0+1] + lat.phi[4*n1+1] + lat.phi[4*n2+1] + lat.phi[4*n3+1] + lat.phi[4*n4+1] + lat.phi[4*n5+1];
        const double nb2 = lat.phi[4*n0+2] + lat.phi[4*n1+2] + lat.phi[4*n2+2] + lat.phi[4*n3+2] + lat.phi[4*n4+2] + lat.phi[4*n5+2];
        const double nb3 = lat.phi[4*n0+3] + lat.phi[4*n1+3] + lat.phi[4*n2+3] + lat.phi[4*n3+3] + lat.phi[4*n4+3] + lat.phi[4*n5+3];

        const double dSp = (3.0 + 0.5 * mh2) * dp2
                         - ((np0-p0)*nb0 + (np1-p1)*nb1 + (np2-p2)*nb2 + (np3-p3)*nb3)
                         + 0.25 * lh * (np2s*np2s - op2*op2) + 0.5 * lhs * dp2 * s2;
        const double nm = m_cur + dp2 * inv_VaT;
        const int bn = muca ? muca->bin_of(nm) : 0;
        const double dEp = dSp + (muca ? (muca->eta[bn] - muca->eta[b_cur]) : 0.0);

        double cur_p2 = op2;
        if (dEp <= 0.0 || rng.uniform() < std::exp(-dEp)) {
            lat.phi[i4] = np0; lat.phi[i4+1] = np1; lat.phi[i4+2] = np2; lat.phi[i4+3] = np3;
            lat.Oh += dp2; cur_p2 = np2s; m_cur = nm; b_cur = bn; ++ap;
        }

        // Fixed detailed balance: cur_p2 (NOT unconditionally proposed np2s!)
        const double p2s = buggy_new_p2 ? np2s : cur_p2;
        const double ns = sv + step_s * rng.uniform_sym(), ns2 = ns * ns, ds2 = ns2 - s2;
        const double nbs = lat.s[n0] + lat.s[n1] + lat.s[n2] + lat.s[n3] + lat.s[n4] + lat.s[n5];
        const double dSs = (3.0 + 0.5 * ms2) * ds2 - (ns - sv) * nbs
                         + 0.25 * ls * (ns2*ns2 - s2*s2) + 0.5 * lhs * p2s * ds2;
        const double nm2 = m_cur - ds2 * inv_VaT;
        const int bn2 = muca ? muca->bin_of(nm2) : 0;
        const double dEs = dSs + (muca ? (muca->eta[bn2] - muca->eta[b_cur]) : 0.0);
        if (dEs <= 0.0 || rng.uniform() < std::exp(-dEs)) {
            lat.s[i] = ns; lat.Os += ds2; m_cur = nm2; b_cur = bn2; ++as;
        }
    }
    // Two O(4) microcanonical overrelaxation sweeps (preserve |Phi_x|^2, M, S_lat)
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < V; ++i) {
            const int i4 = 4 * i;
            const int n0 = lat.xm[i], n1 = lat.xp[i], n2 = lat.ym[i], n3 = lat.yp[i], n4 = lat.zm[i], n5 = lat.zp[i];
            const double nb0 = lat.phi[4*n0]   + lat.phi[4*n1]   + lat.phi[4*n2]   + lat.phi[4*n3]   + lat.phi[4*n4]   + lat.phi[4*n5];
            const double nb1 = lat.phi[4*n0+1] + lat.phi[4*n1+1] + lat.phi[4*n2+1] + lat.phi[4*n3+1] + lat.phi[4*n4+1] + lat.phi[4*n5+1];
            const double nb2 = lat.phi[4*n0+2] + lat.phi[4*n1+2] + lat.phi[4*n2+2] + lat.phi[4*n3+2] + lat.phi[4*n4+2] + lat.phi[4*n5+2];
            const double nb3 = lat.phi[4*n0+3] + lat.phi[4*n1+3] + lat.phi[4*n2+3] + lat.phi[4*n3+3] + lat.phi[4*n4+3] + lat.phi[4*n5+3];
            const double nbsq = nb0*nb0 + nb1*nb1 + nb2*nb2 + nb3*nb3;
            if (nbsq > 1e-18) {
                const double dot = lat.phi[i4]*nb0 + lat.phi[i4+1]*nb1 + lat.phi[i4+2]*nb2 + lat.phi[i4+3]*nb3;
                const double c = 2.0 * dot / nbsq;
                lat.phi[i4] = c*nb0 - lat.phi[i4]; lat.phi[i4+1] = c*nb1 - lat.phi[i4+1];
                lat.phi[i4+2] = c*nb2 - lat.phi[i4+2]; lat.phi[i4+3] = c*nb3 - lat.phi[i4+3];
            }
        }
    }
    // Exact global Z_2 singlet flip
    if (rng.uniform() < 0.5) for (int i = 0; i < V; ++i) lat.s[i] = -lat.s[i];
    if (acc_phi_out) *acc_phi_out = double(ap) / double(V);
    if (acc_s_out) *acc_s_out = double(as) / double(V);
    return m_cur;
}

struct ChainResult {
    std::vector<double> sample_M, sample_Oh, sample_Os, sample_Ohh, sample_Oss, sample_Ohs, sample_eta;
    int round_trips = 0, clamped_lo = 0, clamped_hi = 0;
    double mean_acc_phi = 0, mean_acc_s = 0;
};

struct ReweightObs {
    double log_P_h, log_P_s, log_P_max_h, log_P_max_s, log_P_min;
    int b_max_h, b_max_s, b_min;
    double avg_Oh_h, avg_Os_h, avg_Ohh_h, avg_Oss_h, avg_Ohs_h;
    double avg_Oh_s, avg_Os_s, avg_Ohh_s, avg_Oss_s, avg_Ohs_s;
};

ReweightObs evaluate_reweighted(const std::vector<const ChainResult*>& chains,
                                const MucaBins& muca, double m_cut,
                                const EFT3DParams& p_sim, const EFT3DParams& p_tgt) {
    const int nb = muca.n_bins;
    constexpr double ni = -std::numeric_limits<double>::infinity();
    const double dmh = p_tgt.m_h_hat_sq - p_sim.m_h_hat_sq, dms = p_tgt.m_s_hat_sq - p_sim.m_s_hat_sq;
    const double dlh = p_tgt.lam_h_hat - p_sim.lam_h_hat, dls = p_tgt.lam_s_hat - p_sim.lam_s_hat, dlhs = p_tgt.lam_hs_hat - p_sim.lam_hs_hat;

    double max_lw = ni;
    for (const ChainResult* ch : chains)
        for (size_t k = 0; k < ch->sample_M.size(); ++k) {
            const double lw = ch->sample_eta[k] - 0.5*dmh*ch->sample_Oh[k] - 0.5*dms*ch->sample_Os[k]
                            - 0.25*dlh*ch->sample_Ohh[k] - 0.25*dls*ch->sample_Oss[k] - 0.5*dlhs*ch->sample_Ohs[k];
            if (lw > max_lw) max_lw = lw;
        }
    std::vector<double> lP(nb, ni);
    double wh = 0, ws = 0, ohh = 0, osh = 0, o2hh = 0, o2sh = 0, ohsh = 0;
    double ohs = 0, oss = 0, o2hs = 0, o2ss = 0, ohss = 0;
    for (const ChainResult* ch : chains)
        for (size_t k = 0; k < ch->sample_M.size(); ++k) {
            const double m = ch->sample_M[k];
            const double lw = ch->sample_eta[k] - 0.5*dmh*ch->sample_Oh[k] - 0.5*dms*ch->sample_Os[k]
                            - 0.25*dlh*ch->sample_Ohh[k] - 0.25*dls*ch->sample_Oss[k] - 0.5*dlhs*ch->sample_Ohs[k];
            const double w = std::exp(lw - max_lw);
            const int b = muca.bin_of(m);
            lP[b] = logsumexp(lP[b], lw - max_lw);
            if (m >= m_cut) {
                wh += w; ohh += w*ch->sample_Oh[k]; osh += w*ch->sample_Os[k];
                o2hh += w*ch->sample_Ohh[k]; o2sh += w*ch->sample_Oss[k]; ohsh += w*ch->sample_Ohs[k];
            } else {
                ws += w; ohs += w*ch->sample_Oh[k]; oss += w*ch->sample_Os[k];
                o2hs += w*ch->sample_Ohh[k]; o2ss += w*ch->sample_Oss[k]; ohss += w*ch->sample_Ohs[k];
            }
        }
    ReweightObs o{};
    o.log_P_h = wh > 0 ? std::log(wh) : ni; o.log_P_s = ws > 0 ? std::log(ws) : ni;
    o.avg_Oh_h = wh > 0 ? ohh/wh : 0; o.avg_Os_h = wh > 0 ? osh/wh : 0;
    o.avg_Ohh_h = wh > 0 ? o2hh/wh : 0; o.avg_Oss_h = wh > 0 ? o2sh/wh : 0; o.avg_Ohs_h = wh > 0 ? ohsh/wh : 0;
    o.avg_Oh_s = ws > 0 ? ohs/ws : 0; o.avg_Os_s = ws > 0 ? oss/ws : 0;
    o.avg_Ohh_s = ws > 0 ? o2hs/ws : 0; o.avg_Oss_s = ws > 0 ? o2ss/ws : 0; o.avg_Ohs_s = ws > 0 ? ohss/ws : 0;
    o.log_P_max_h = ni; o.b_max_h = nb / 2; o.log_P_max_s = ni; o.b_max_s = 0;
    for (int b = 0; b < nb; ++b) {
        if (muca.center(b) >= m_cut) { if (lP[b] > o.log_P_max_h) { o.log_P_max_h = lP[b]; o.b_max_h = b; } }
        else                         { if (lP[b] > o.log_P_max_s) { o.log_P_max_s = lP[b]; o.b_max_s = b; } }
    }
    o.log_P_min = std::min(o.log_P_max_h, o.log_P_max_s); o.b_min = o.b_max_s;
    for (int b = std::min(o.b_max_s, o.b_max_h); b <= std::max(o.b_max_s, o.b_max_h); ++b) {
        if (lP[b] > ni * 0.5 && lP[b] < o.log_P_min) { o.log_P_min = lP[b]; o.b_min = b; }
    }
    return o;
}

struct LatticeAnalysis {
    bool bracket_found = false, valid = false;
    double T_c = 0, dOh_over_V = 0, dOs_over_V = 0, dOhh_over_V = 0, dOss_over_V = 0, dOhs_over_V = 0;
    double L_over_T4 = 0, L_fd_over_T4 = 0, L_mass_only_over_T4 = 0, alpha_theta = 0;
    double barrier_log = 0, sigma_over_T3 = 0, T_n = 0, beta_over_H = 0;
    double m_peak_s = 0, m_peak_h = 0, m_valley = 0;
};

LatticeAnalysis analyze_subset(const BenchmarkParams& bp, const EFT3DParams& p_sim,
                               const std::vector<const ChainResult*>& chains,
                               const MucaBins& muca, double m_cut, bool buggy_sunset = false) {
    LatticeAnalysis out{};
    const double a = p_sim.a, V = double(bp.Lx * bp.Ly * bp.Lz);
    auto eq_fn = [&](double T) {
        const EFT3DParams pt = compute_eft3d(bp, T, a, buggy_sunset);
        const auto o = evaluate_reweighted(chains, muca, m_cut, p_sim, pt);
        return o.log_P_h - o.log_P_s;
    };
    const double slo = 0.85 * p_sim.T, shi = 1.15 * p_sim.T;
    double T_lo = 0, T_hi = 0, f_lo = 0;
    for (int i = 0; i <= 30; ++i) {
        const double T = slo + (shi - slo) * (i / 30.0), f = eq_fn(T);
        if (i > 0 && std::isfinite(f_lo) && std::isfinite(f) && f_lo * f <= 0.0) {
            T_lo = slo + (shi - slo) * ((i - 1) / 30.0); T_hi = T; out.bracket_found = true; break;
        }
        f_lo = f;
    }
    if (!out.bracket_found) return out;
    for (int it = 0; it < 44; ++it) {
        const double m = 0.5 * (T_lo + T_hi), fm = eq_fn(m);
        if (f_lo * fm <= 0.0) T_hi = m; else { T_lo = m; f_lo = fm; }
    }
    const double Tc = 0.5 * (T_lo + T_hi);
    const EFT3DParams pc = compute_eft3d(bp, Tc, a, buggy_sunset);
    const auto obs = evaluate_reweighted(chains, muca, m_cut, p_sim, pc);

    const double dOh = obs.avg_Oh_h - obs.avg_Oh_s, dOs = obs.avg_Os_h - obs.avg_Os_s;
    const double dOhh = obs.avg_Ohh_h - obs.avg_Ohh_s, dOss = obs.avg_Oss_h - obs.avg_Oss_s, dOhs = obs.avg_Ohs_h - obs.avg_Ohs_s;
    const double dSdT = 0.5 * pc.dm_h_hat_sq_dT * dOh + 0.5 * pc.dm_s_hat_sq_dT * dOs
                      + 0.25 * pc.dlam_h_hat_dT * dOhh + 0.25 * pc.dlam_s_hat_dT * dOss + 0.5 * pc.dlam_hs_hat_dT * dOhs;
    const double L_ex = dSdT / (V * a * a * a * Tc * Tc);
    const double dT_fd = 1e-4 * Tc;
    // Cross-check Clausius-Clapeyron directly against finite-difference slope of ln(P_h / P_s)
    const double L_fd = -((eq_fn(Tc + dT_fd) - eq_fn(Tc - dT_fd)) / (2.0 * dT_fd)) / (V * a * a * a * Tc * Tc);
    // Naive 2-term mass-only formula (corrected 1/Tc^2 units; solve.cpp line 756 also divided by Tc^3!)
    const double L_mo = 0.5 * (pc.dm_h3_sq_dT * (dOh / (V * a)) + pc.dm_s3_sq_dT * (dOs / (V * a))) / (Tc * Tc);
    const double rho_r = (PI * PI / 30.0) * G_STAR;
    const double alpha_th = L_ex / (4.0 * rho_r);
    const double barrier = std::max(0.0, 0.5 * (obs.log_P_max_h + obs.log_P_max_s) - obs.log_P_min);
    const double sig_T3 = (barrier / (2.0 * double(bp.Lx * bp.Ly) * a * a)) / (Tc * Tc);

    double Tn = 0, bH = 0;
    if (sig_T3 > 1e-6 && L_ex > 1e-6) {
        const double eta_n = std::sqrt((16.0 * PI * std::pow(sig_T3, 3)) / (3.0 * S3_OVER_T_NUC * L_ex * L_ex));
        if (eta_n < 0.85) { Tn = Tc * (1.0 - eta_n); bH = 2.0 * S3_OVER_T_NUC * (Tn / (Tc - Tn)); }
    }
    out.T_c = Tc; out.dOh_over_V = dOh/V; out.dOs_over_V = dOs/V;
    out.dOhh_over_V = dOhh/V; out.dOss_over_V = dOss/V; out.dOhs_over_V = dOhs/V;
    out.L_over_T4 = L_ex; out.L_fd_over_T4 = L_fd; out.L_mass_only_over_T4 = L_mo;
    out.alpha_theta = alpha_th; out.barrier_log = barrier; out.sigma_over_T3 = sig_T3;
    out.T_n = Tn; out.beta_over_H = bH;
    out.m_peak_s = muca.center(obs.b_max_s); out.m_peak_h = muca.center(obs.b_max_h); out.m_valley = muca.center(obs.b_min);
    out.valid = (barrier > 0.0) && (dOh > 0.0) && (dOs < 0.0) && (L_ex > 0.0);
    return out;
}

double jk_err(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    double s2 = 0; for (double x : v) s2 += (x - mean) * (x - mean);
    return std::sqrt(((double(v.size()) - 1.0) / double(v.size())) * s2);
}

BenchmarkParams make_bp(int Lxy, int Lz, double aT, double lhs, double ls, double tct,
                        int n_ch, int n_ueq, int n_usw, int n_mr, int n_msw, int n_eq, int n_pr, int str,
                        const std::string& lbl, uint64_t seed) {
    BenchmarkParams bp{};
    bp.label = lbl; bp.lambda_h_4d = LAMBDA_H_4D; bp.lambda_s_4d = ls; bp.lambda_hs_4d = lhs;
    bp.mu_h_sq = -0.5 * M_H * M_H;
    bp.c_h = (3*G_SU2*G_SU2 + GP_U1*GP_U1)/16.0 + 0.25*Y_TOP*Y_TOP + 0.5*bp.lambda_h_4d + lhs/12.0;
    bp.c_s = 0.25*ls + lhs/3.0; bp.T_c_tree = tct;
    const double mh2_tc = bp.mu_h_sq + bp.c_h*tct*tct;
    bp.mu_s_sq = -std::sqrt(ls/bp.lambda_h_4d)*(-mh2_tc) - bp.c_s*tct*tct;
    bp.m_s_phys_T0 = std::sqrt(std::max(0.0, bp.mu_s_sq + lhs*V_EW*V_EW));
    bp.d_EW_ratio_T0 = ((bp.mu_h_sq*bp.mu_h_sq)/bp.lambda_h_4d) / ((bp.mu_s_sq*bp.mu_s_sq)/ls);
    bp.Lx = Lxy; bp.Ly = Lxy; bp.Lz = Lz; bp.aT = aT;
    bp.n_chains = n_ch; bp.n_umb_eq = n_ueq; bp.n_umb_sw = n_usw;
    bp.n_muca_rounds = n_mr; bp.n_muca_sw = n_msw; bp.n_eq = n_eq; bp.n_prod = n_pr; bp.stride = str;
    bp.seed_base = seed;
    return bp;
}

struct RunOutput {
    BenchmarkParams bp; PertResult p1, p2;
    double T_sim, mh2_ex, ms2_ex, mh2_bg, ms2_bg, step_phi, step_s, muca_flat, prod_flat, eta_span;
    bool buggy_sunset, buggy_new_p2;
    LatticeAnalysis full;
    double err_Tc, err_L, err_alpha, err_sigma, err_Tn, err_beta, acc_phi, acc_s;
    int rt, clamped_lo, clamped_hi, total_samples, valid_jk;
    double elapsed_sec;
};

RunOutput run_point(const BenchmarkParams& bp, double T_sim, bool buggy_sunset = false, bool buggy_new_p2 = false) {
    const auto t0 = std::chrono::steady_clock::now();
    RunOutput ro{};
    ro.bp = bp; ro.p1 = solve_pert(bp, 1); ro.p2 = solve_pert(bp, 2); ro.T_sim = T_sim;
    ro.buggy_sunset = buggy_sunset; ro.buggy_new_p2 = buggy_new_p2;
    const double a_sim = bp.aT / T_sim;
    const EFT3DParams p_sim = compute_eft3d(bp, T_sim, a_sim, buggy_sunset);
    const EFT3DParams p_ex = compute_eft3d(bp, T_sim, a_sim, false);
    ro.mh2_ex = p_ex.m_h_hat_sq; ro.ms2_ex = p_ex.m_s_hat_sq;
    ro.mh2_bg = p_sim.m_h_hat_sq_buggy; ro.ms2_bg = p_sim.m_s_hat_sq_buggy;

    // Independent adaptive step tuning in Higgs phase (retained through all stages)
    double step_phi = 0.45, step_s = 0.85;
    {
        Rng rng0(bp.seed_base ^ 0x123456789ABCDEF0ULL);
        Lattice lh(bp.Lx, bp.Ly, bp.Lz);
        lh.init_phase(+1, 0.6, 0.6, rng0);
        double ap_s = 0, as_s = 0;
        for (int sw = 0; sw < 240; ++sw) {
            double ap = 0, as = 0;
            mc_sweep(lh, p_sim, bp.aT, nullptr, step_phi, step_s, rng0, &ap, &as, buggy_new_p2);
            ap_s += ap; as_s += as;
            if ((sw + 1) % 20 == 0) {
                if (sw < 200) {
                    if (ap_s/20 < 0.42) step_phi *= 0.86; else if (ap_s/20 > 0.54) step_phi *= 1.16;
                    if (as_s/20 < 0.42) step_s *= 0.86;   else if (as_s/20 > 0.54) step_s *= 1.16;
                }
                ap_s = 0; as_s = 0; lh.recompute_ops();
            }
        }
    }
    ro.step_phi = step_phi; ro.step_s = step_s;

    // Symmetric continuum-finite coordinate M in [-3.2, +3.8] (70 bins, dm=0.10)
    constexpr int NB = 70;
    const double m_min = -3.2, m_max = 3.8;
    const double m_cut = buggy_sunset ? -1.0 : 0.0;
    MucaBins muca(NB, m_min, m_max);
    double last_flat = 0;
    {
        constexpr int W = 22;
        const double w_lo = buggy_sunset ? -2.4 : -1.6;
        const double w_hi = buggy_sunset ? +1.0 : +2.6;
        constexpr double k_umb = 80.0;
        std::vector<std::vector<double>> Hw(W, std::vector<double>(NB, 0.0));
        std::vector<std::array<double, NB>> Uw(W);

        #pragma omp parallel for schedule(static) num_threads(bp.n_chains)
        for (int w = 0; w < W; ++w) {
            const double mw = w_lo + (w_hi - w_lo) * (double(w) / double(W - 1));
            MucaBins wm(NB, m_min, m_max);
            for (int b = 0; b < NB; ++b) { const double d = wm.center(b) - mw; wm.eta[b] = 0.5*k_umb*d*d; Uw[w][b] = wm.eta[b]; }
            Lattice lat(bp.Lx, bp.Ly, bp.Lz);
            Rng rw(bp.seed_base ^ (0xA5A50000ULL + uint64_t(w) * 1315423911ULL));
            lat.init_phase(mw >= m_cut ? +1 : -1, 0.65, 0.6, rw);
            for (int sw = 0; sw < bp.n_umb_eq; ++sw) {
                mc_sweep(lat, p_sim, bp.aT, &wm, step_phi, step_s, rw, nullptr, nullptr, buggy_new_p2);
                if ((sw + 1) % 40 == 0) lat.recompute_ops();
            }
            for (int sw = 0; sw < bp.n_umb_sw; ++sw) {
                const double m = mc_sweep(lat, p_sim, bp.aT, &wm, step_phi, step_s, rw, nullptr, nullptr, buggy_new_p2);
                Hw[w][wm.bin_of(m)] += 1.0;
                if ((sw + 1) % 40 == 0) lat.recompute_ops();
            }
        }
        std::vector<double> Ht(NB, 0.0), f(W, 0.0), lP(NB, -1e30);
        constexpr double ni = -std::numeric_limits<double>::infinity();
        for (int w = 0; w < W; ++w) for (int b = 0; b < NB; ++b) Ht[b] += Hw[w][b];
        const double lNw = std::log(double(bp.n_umb_sw));
        for (int it = 0; it < 300; ++it) {
            for (int b = 0; b < NB; ++b) {
                if (Ht[b] <= 0.0) { lP[b] = ni; continue; }
                double ld = ni;
                for (int w = 0; w < W; ++w) ld = logsumexp(ld, lNw + f[w] - Uw[w][b]);
                lP[b] = std::log(Ht[b]) - ld;
            }
            for (int w = 0; w < W; ++w) {
                double lz = ni;
                for (int b = 0; b < NB; ++b) if (lP[b] > ni * 0.5) lz = logsumexp(lz, lP[b] - Uw[w][b]);
                f[w] = -lz;
            }
            const double f0 = f[0]; for (double& x : f) x -= f0;
        }
        int fv = -1, lv = -1;
        for (int b = 0; b < NB; ++b) if (Ht[b] >= 5.0 && lP[b] > ni * 0.5) { muca.eta[b] = lP[b]; if (fv == -1) fv = b; lv = b; }
        if (fv >= 0) {
            for (int b = 0; b < fv; ++b) muca.eta[b] = muca.eta[fv];
            for (int b = lv + 1; b < NB; ++b) muca.eta[b] = muca.eta[lv];
        }
        // Gentle Berg MUCA refinement rounds
        const int ba0 = muca.bin_of(buggy_sunset ? -2.0 : -1.0), ba1 = muca.bin_of(buggy_sunset ? 0.5 : 2.0);
        for (int rnd = 0; rnd < bp.n_muca_rounds; ++rnd) {
            std::vector<std::vector<double>> Hl(bp.n_chains, std::vector<double>(NB, 0.0));
            #pragma omp parallel for schedule(static) num_threads(bp.n_chains)
            for (int c = 0; c < bp.n_chains; ++c) {
                Lattice lat(bp.Lx, bp.Ly, bp.Lz);
                Rng rr(bp.seed_base ^ (0x55AA0000ULL + uint64_t(rnd) * 10007ULL + uint64_t(c) * 31337ULL));
                lat.init_phase((c % 2 == 0) ? +1 : -1, 0.65, 0.6, rr);
                for (int sw = 0; sw < 300; ++sw) {
                    mc_sweep(lat, p_sim, bp.aT, &muca, step_phi, step_s, rr, nullptr, nullptr, buggy_new_p2);
                    if ((sw + 1) % 40 == 0) lat.recompute_ops();
                }
                for (int sw = 0; sw < bp.n_muca_sw; ++sw) {
                    const double m = mc_sweep(lat, p_sim, bp.aT, &muca, step_phi, step_s, rr, nullptr, nullptr, buggy_new_p2);
                    Hl[c][muca.bin_of(m)] += 1.0;
                    if ((sw + 1) % 40 == 0) lat.recompute_ops();
                }
            }
            std::vector<double> H(NB, 0.0);
            for (int c = 0; c < bp.n_chains; ++c) for (int b = 0; b < NB; ++b) H[b] += Hl[c][b];
            for (int b = 0; b < NB; ++b) if (H[b] >= 5.0) muca.eta[b] += 0.6 * std::log(H[b]);
            // Keep outer tails equal to nearest updated boundary (no artificial cliff!)
            int hfv = -1, hlv = -1;
            for (int b = 0; b < NB; ++b) if (H[b] >= 5.0) { if (hfv == -1) hfv = b; hlv = b; }
            if (hfv >= 0) {
                for (int b = 0; b < hfv; ++b) muca.eta[b] = muca.eta[hfv];
                for (int b = hlv + 1; b < NB; ++b) muca.eta[b] = muca.eta[hlv];
            }
            double s = 0, hm = 1e30; int cnt = 0;
            for (int b = ba0; b <= ba1; ++b) { s += H[b]; hm = std::min(hm, H[b]); ++cnt; }
            last_flat = (s > 0 && cnt > 0) ? (hm / (s / double(cnt))) : 0.0;
            const double mn = *std::min_element(muca.eta.begin(), muca.eta.end());
            for (double& e : muca.eta) e -= mn;
        }
        const double mn = *std::min_element(muca.eta.begin(), muca.eta.end());
        const double mx = *std::max_element(muca.eta.begin(), muca.eta.end());
        for (double& e : muca.eta) e -= mn;
        ro.eta_span = mx - mn;
    }
    ro.muca_flat = last_flat;

    // Stage 2: Parallel independent production chains with FROZEN weights (exact detailed balance!)
    const int n_ch = bp.n_chains;
    std::vector<ChainResult> chains(n_ch);
    std::vector<std::vector<double>> prod_h(n_ch, std::vector<double>(NB, 0.0));
    const double rt_lo = buggy_sunset ? -1.6 : -0.6;
    const double rt_hi = buggy_sunset ? -0.1 : +1.0;

    #pragma omp parallel for schedule(static) num_threads(n_ch)
    for (int c = 0; c < n_ch; ++c) {
        ChainResult& cr = chains[c];
        Lattice lat(bp.Lx, bp.Ly, bp.Lz);
        Rng rng(bp.seed_base + 0xDEADBEEFCAFEULL + uint64_t(c) * 7919ULL);
        lat.init_phase((c % 2 == 0) ? +1 : -1, 0.65, 0.6, rng);
        for (int sw = 0; sw < bp.n_eq; ++sw) {
            mc_sweep(lat, p_sim, bp.aT, &muca, step_phi, step_s, rng, nullptr, nullptr, buggy_new_p2);
            if ((sw + 1) % 50 == 0) lat.recompute_ops();
        }
        int last_phase = 0; double aps = 0, ass = 0;
        for (int sw = 0; sw < bp.n_prod; ++sw) {
            double ap = 0, as = 0;
            const double m = mc_sweep(lat, p_sim, bp.aT, &muca, step_phi, step_s, rng, &ap, &as, buggy_new_p2);
            aps += ap; ass += as;
            prod_h[c][muca.bin_of(m)] += 1.0;
            if (m < m_min) ++cr.clamped_lo;
            if (m > m_max) ++cr.clamped_hi;
            if (m < rt_lo) { if (last_phase == 1) ++cr.round_trips; last_phase = -1; }
            else if (m > rt_hi) { if (last_phase == -1) ++cr.round_trips; last_phase = 1; }
            if ((sw + 1) % bp.stride == 0) {
                cr.sample_M.push_back(m); cr.sample_Oh.push_back(lat.Oh); cr.sample_Os.push_back(lat.Os);
                cr.sample_Ohh.push_back(lat.Ohh); cr.sample_Oss.push_back(lat.Oss); cr.sample_Ohs.push_back(lat.Ohs);
                cr.sample_eta.push_back(muca.eta[muca.bin_of(m)]);
            }
            if ((sw + 1) % 50 == 0) lat.recompute_ops();
        }
        cr.mean_acc_phi = aps / double(bp.n_prod); cr.mean_acc_s = ass / double(bp.n_prod);
    }
    // Production flatness over active transition window
    {
        const int ba0 = muca.bin_of(buggy_sunset ? -2.0 : -1.0), ba1 = muca.bin_of(buggy_sunset ? 0.5 : 2.0);
        double sum = 0, mn = 1e30; int cnt = 0;
        for (int b = ba0; b <= ba1; ++b) {
            double hb = 0; for (int c = 0; c < n_ch; ++c) hb += prod_h[c][b];
            sum += hb; mn = std::min(mn, hb); ++cnt;
        }
        ro.prod_flat = (sum > 0 && cnt > 0) ? (mn / (sum / double(cnt))) : 0.0;
    }

    std::vector<const ChainResult*> ptrs;
    for (int c = 0; c < n_ch; ++c) {
        ptrs.push_back(&chains[c]); ro.rt += chains[c].round_trips;
        ro.clamped_lo += chains[c].clamped_lo; ro.clamped_hi += chains[c].clamped_hi;
        ro.total_samples += int(chains[c].sample_M.size());
        ro.acc_phi += chains[c].mean_acc_phi; ro.acc_s += chains[c].mean_acc_s;
    }
    ro.acc_phi /= double(n_ch); ro.acc_s /= double(n_ch);

    ro.full = analyze_subset(bp, p_sim, ptrs, muca, m_cut, buggy_sunset);
    std::vector<double> jT, jL, ja, js, jn, jb;
    for (int g = 0; g < n_ch; ++g) {
        std::vector<const ChainResult*> sub;
        for (int c = 0; c < n_ch; ++c) if (c != g) sub.push_back(&chains[c]);
        const auto a = analyze_subset(bp, p_sim, sub, muca, m_cut, buggy_sunset);
        if (a.bracket_found) { jT.push_back(a.T_c); jL.push_back(a.L_over_T4); ja.push_back(a.alpha_theta); js.push_back(a.sigma_over_T3); jn.push_back(a.T_n); jb.push_back(a.beta_over_H); }
    }
    ro.valid_jk = int(jT.size());
    ro.err_Tc = jk_err(jT); ro.err_L = jk_err(jL); ro.err_alpha = jk_err(ja);
    ro.err_sigma = jk_err(js); ro.err_Tn = jk_err(jn); ro.err_beta = jk_err(jb);
    ro.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return ro;
}

void write_run_json(std::ostream& os, const RunOutput& r, bool last) {
    os << std::setprecision(10);
    os << "    {\n";
    os << "      \"label\": \"" << r.bp.label << "\",\n";
    os << "      \"buggy_sunset\": " << (r.buggy_sunset ? "true" : "false") << ",\n";
    os << "      \"buggy_new_p2\": " << (r.buggy_new_p2 ? "true" : "false") << ",\n";
    os << "      \"Lx\": " << r.bp.Lx << ", \"Ly\": " << r.bp.Ly << ", \"Lz\": " << r.bp.Lz << ",\n";
    os << "      \"aT\": " << r.bp.aT << ",\n";
    os << "      \"lambda_hs\": " << r.bp.lambda_hs_4d << ", \"lambda_s\": " << r.bp.lambda_s_4d << ", \"T_c_tree\": " << r.bp.T_c_tree << ",\n";
    os << "      \"m_s_phys_T0_GeV\": " << r.bp.m_s_phys_T0 << ", \"EW_global_min_ratio\": " << r.bp.d_EW_ratio_T0 << ",\n";
    os << "      \"n_chains\": " << r.bp.n_chains << ", \"n_prod_sweeps_per_chain\": " << r.bp.n_prod << ",\n";
    os << "      \"seed_base\": " << r.bp.seed_base << ",\n";
    os << "      \"T_sim_GeV\": " << r.T_sim << ",\n";
    os << "      \"pert_1L\": {\"T_c_GeV\": " << r.p1.T_c << ", \"L_over_T4\": " << r.p1.L_over_T4
       << ", \"alpha_theta\": " << r.p1.alpha_theta << ", \"sigma_over_T3\": " << r.p1.sigma_over_T3
       << ", \"min_S3_over_T\": " << r.p1.min_S3_over_T << ", \"T_n_GeV\": " << r.p1.T_n << ", \"beta_over_H\": " << r.p1.beta_over_H << "},\n";
    os << "      \"pert_2L\": {\"T_c_GeV\": " << r.p2.T_c << ", \"L_over_T4\": " << r.p2.L_over_T4
       << ", \"alpha_theta\": " << r.p2.alpha_theta << ", \"phi_c_over_T\": " << r.p2.phi_c_over_T << ", \"s_c_over_T\": " << r.p2.s_c_over_T << "},\n";
    os << "      \"bare_mass_check\": {\"mh2_exact\": " << r.mh2_ex << ", \"ms2_exact\": " << r.ms2_ex
       << ", \"mh2_buggy\": " << r.mh2_bg << ", \"ms2_buggy\": " << r.ms2_bg << "},\n";
    os << "      \"muca\": {\"step_phi\": " << r.step_phi << ", \"step_s\": " << r.step_s
       << ", \"eta_span\": " << r.eta_span << ", \"muca_flatness\": " << r.muca_flat << ", \"prod_flatness\": " << r.prod_flat
       << ", \"acc_phi\": " << r.acc_phi << ", \"acc_s\": " << r.acc_s
       << ", \"clamped_lo\": " << r.clamped_lo << ", \"clamped_hi\": " << r.clamped_hi
       << ", \"total_round_trips\": " << r.rt << ", \"total_samples\": " << r.total_samples << "},\n";
    os << "      \"lattice\": {\"bracket_found\": " << (r.full.bracket_found ? "true" : "false")
       << ", \"valid\": " << (r.full.valid ? "true" : "false") << ", \"valid_jk\": " << r.valid_jk
       << ", \"T_c_GeV\": " << r.full.T_c << ", \"T_c_err\": " << r.err_Tc
       << ", \"dOh_over_V\": " << r.full.dOh_over_V << ", \"dOs_over_V\": " << r.full.dOs_over_V
       << ", \"dOhh_over_V\": " << r.full.dOhh_over_V << ", \"dOss_over_V\": " << r.full.dOss_over_V << ", \"dOhs_over_V\": " << r.full.dOhs_over_V
       << ", \"L_over_T4\": " << r.full.L_over_T4 << ", \"L_fd_over_T4\": " << r.full.L_fd_over_T4
       << ", \"L_err\": " << r.err_L << ", \"L_mass_only_over_T4\": " << r.full.L_mass_only_over_T4
       << ", \"alpha_theta\": " << r.full.alpha_theta << ", \"alpha_err\": " << r.err_alpha
       << ", \"barrier_log\": " << r.full.barrier_log << ", \"sigma_over_T3\": " << r.full.sigma_over_T3 << ", \"sigma_err\": " << r.err_sigma
       << ", \"T_n_GeV\": " << r.full.T_n << ", \"T_n_err\": " << r.err_Tn << ", \"beta_over_H\": " << r.full.beta_over_H << ", \"beta_err\": " << r.err_beta
       << ", \"m_peak_s\": " << r.full.m_peak_s << ", \"m_peak_h\": " << r.full.m_peak_h << ", \"m_valley\": " << r.full.m_valley << "}\n";
    os << "    }" << (last ? "\n" : ",\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path = "benchmark_results.json";
    bool check_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--check-only") check_only = true;
    }

    const DBResult db_bug = check_db_16state(true), db_fix = check_db_16state(false);
    std::cout << "[DB-16] buggy_res=" << std::scientific << db_bug.stat_res
              << " bias_s2=" << std::fixed << std::setprecision(2) << db_bug.bias_s2_pct
              << "% bias_p2=" << db_bug.bias_p2_pct << "% | fixed_res=" << std::scientific << db_fix.stat_res << "\n";

    const auto bp_t15 = make_bp(32, 64, 1.0/6.0, 1.60, 0.50, 95.0, 1, 1, 1, 0, 1, 1, 1, 1, "orig_t15", 1);
    const auto p1_t15 = solve_pert(bp_t15, 1);
    const double a_t15 = (1.0/6.0) / p1_t15.T_c;
    const auto e_ex = compute_eft3d(bp_t15, p1_t15.T_c, a_t15, false);
    const auto e_bg = compute_eft3d(bp_t15, p1_t15.T_c, a_t15, true);
    const double t15_dmh = (e_bg.m_h_hat_sq - e_ex.m_h_hat_sq) / (1.0 / 36.0);
    const double t15_dms = (e_bg.m_s_hat_sq - e_ex.m_s_hat_sq) / (1.0 / 36.0);
    std::cout << std::fixed << std::setprecision(6) << "[MASS-T15] dmh/T2=" << t15_dmh << " dms/T2=" << t15_dms << "\n";
    if (check_only) return 0;

    // Nucleating two-step O(4) x Z_2 benchmark:
    // lambda_hs = 0.45, lambda_s = 0.50, T_c_tree = 115.0 GeV
    // (m_s(T=0)=140.0 GeV, EW_ratio=4.02, T_c(1L)=110.35, T_c(2L)=112.02,
    //  L(1L)=0.648, L(2L)=0.552, sigma(1L)=0.306, min S3/T (1L)=112.5 < 140)
    constexpr double T_SIM = 113.0;
    std::vector<RunOutput> runs;
    runs.push_back(run_point(make_bp(8, 16, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "fixed_L8_a3", 2026122301ULL), T_SIM, false, false));
    runs.push_back(run_point(make_bp(10, 20, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "fixed_L10_a3", 2026122302ULL), T_SIM, false, false));
    runs.push_back(run_point(make_bp(12, 24, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "fixed_L12_a3", 2026122303ULL), T_SIM, false, false));
    runs.push_back(run_point(make_bp(16, 32, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 2200, 4, 2500, 2000, 32000, 8, "fixed_L16_a3", 2026122305ULL), 114.0, false, false));
    runs.push_back(run_point(make_bp(12, 24, 1.0/4.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "fixed_L12_a4", 2026122304ULL), T_SIM, false, false));
    // Controlled single-bug ablations on L=8x8x16, aT=1/3 with identical seed
    runs.push_back(run_point(make_bp(8, 16, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "ablate_buggy_sunset_L8_a3", 2026122301ULL), T_SIM, true, false));
    runs.push_back(run_point(make_bp(8, 16, 1.0/3.0, 0.45, 0.50, 115.0, 8, 600, 1800, 2, 2000, 1500, 24000, 4, "ablate_buggy_newp2_L8_a3", 2026122301ULL), T_SIM, false, true));

    for (const auto& r : runs) {
        std::cout << std::fixed << std::setprecision(4)
                  << "[" << r.bp.label << "] br=" << r.full.bracket_found << " ok=" << r.full.valid
                  << " Tc=" << r.full.T_c << "+/-" << r.err_Tc
                  << " (1L=" << r.p1.T_c << ",2L=" << r.p2.T_c << ")"
                  << " L=" << r.full.L_over_T4 << "+/-" << r.err_L
                  << " (fd=" << r.full.L_fd_over_T4 << ",mo=" << r.full.L_mass_only_over_T4
                  << ",2L=" << r.p2.L_over_T4 << ")"
                  << " sig=" << r.full.sigma_over_T3 << "+/-" << r.err_sigma
                  << " bar=" << r.full.barrier_log
                  << " Tn=" << r.full.T_n << " bH=" << r.full.beta_over_H
                  << " rt=" << r.rt << " pflat=" << std::setprecision(2) << r.prod_flat
                  << " acc=(" << r.acc_phi << "," << r.acc_s << ")"
                  << " cl=(" << r.clamped_lo << "," << r.clamped_hi << ")"
                  << " t=" << r.elapsed_sec << "s\n";
    }

    std::ofstream ofs(out_path);
    ofs << std::setprecision(10) << "{\n"
        << "  \"pc\": \"PC-012168\",\n"
        << "  \"solver\": \"solve_fixed.cpp\",\n"
        << "  \"model\": \"3D O(4) x Z_2 scalar EFT (no SU(2)_L x U(1)_Y gauge fields or A_0/B_0)\",\n"
        << "  \"db_16state\": {\n"
        << "    \"buggy_stat_res\": " << db_bug.stat_res << ", \"buggy_bias_s2_pct\": " << db_bug.bias_s2_pct
        << ", \"buggy_bias_p2_pct\": " << db_bug.bias_p2_pct << ",\n"
        << "    \"fixed_stat_res\": " << db_fix.stat_res << ", \"fixed_bias_s2_pct\": " << db_fix.bias_s2_pct
        << ", \"fixed_bias_p2_pct\": " << db_fix.bias_p2_pct << "\n  },\n"
        << "  \"orig_task15_sunset_residual\": {\"dmh_over_T2\": " << t15_dmh << ", \"dms_over_T2\": " << t15_dms << "},\n"
        << "  \"runs\": [\n";
    for (size_t i = 0; i < runs.size(); ++i) write_run_json(ofs, runs[i], i + 1 == runs.size());
    ofs << "  ]\n}\n";
    return 0;
}
