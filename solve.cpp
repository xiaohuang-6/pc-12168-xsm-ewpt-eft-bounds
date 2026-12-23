// PC-012168: Nonperturbative 3D Lattice EFT Study of Two-Step Electroweak
// Phase Transitions in the Real-Singlet-Extended Standard Model (xSM)
//
// Model: 3D dimensionally reduced O(4) Higgs doublet + dynamical Z2-symmetric
// real singlet scalar field theory with exact 1-loop tadpole and 2-loop
// logarithmic sunset MS-bar -> lattice mass counterterms.
//
// Method:
//  - Multicanonical (Wang-Landau-preconditioned, then frozen-weight) MCMC
//    with adaptive Metropolis + O(4) microcanonical overrelaxation updates.
//  - OpenMP-parallel independent Markov chains for exact Jackknife errors.
//  - Ferrenberg-Swendsen multi-operator reweighting in (O_h, O_s) to locate
//    exact equal-weight T_c, latent heat / alpha, interface tension sigma/T_c^3,
//    and thin-wall/lattice-anchored bubble nucleation parameters (T_n, beta/H*).
//  - Direct comparison against 3D perturbative (tree + 1-loop CW) predictions
//    across portal couplings lambda_hs from moderate to sizable/strong.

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
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
// 3D simple-cubic lattice Watson integral: Sigma / (4*pi)
constexpr double SIGMA_WATSON = 3.17591153562522;
constexpr double SIGMA_OVER_4PI = SIGMA_WATSON / (4.0 * PI);
constexpr double N_H = 4.0;  // O(4) Higgs doublet components

// Standard Model 4D inputs
constexpr double V_EW = 246.22;
constexpr double M_H = 125.1;
constexpr double LAMBDA_H_4D = (M_H * M_H) / (2.0 * V_EW * V_EW);  // ~0.12908
constexpr double G_SU2 = 0.652;
constexpr double GP_U1 = 0.357;
constexpr double Y_TOP = 0.993;
constexpr double G_STAR = 107.75;  // SM (106.75) + 1 real singlet
constexpr double S3_OVER_T_NUC = 140.0;
constexpr double M_PL_RED = 2.435e18;

// Fast deterministic PRNG: xoshiro256** seeded via splitmix64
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
    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    inline double uniform() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double uniform_sym() {
        return 2.0 * uniform() - 1.0;
    }
};

struct BenchmarkParams {
    std::string label;
    double lambda_h_4d;
    double lambda_s_4d;
    double lambda_hs_4d;
    double mu_h_sq;   // negative: m_h^2(T) = mu_h_sq + c_h * T^2
    double mu_s_sq;   // negative: m_s^2(T) = mu_s_sq + c_s * T^2
    double c_h;
    double c_s;
    double T_c_tree;
    double m_s_phys_T0;
    double d_EW_ratio_T0;  // V(v,0)/V(0,v_s) > 1 means EW vacuum global min
    // Lattice geometry
    int Lx, Ly, Lz;
    double aT;  // dimensionless spacing a * T_ref
    int n_wl_sweeps;
    int n_eq_sweeps;
    int n_prod_sweeps;
    int n_bins;
};

struct EFT3DParams {
    double T;
    double m_h3_sq;
    double m_s3_sq;
    double dm_h3_sq_dT;
    double dm_s3_sq_dT;
    double lam_h3;
    double lam_s3;
    double lam_hs3;
    // Bare lattice parameters (in lattice units a = 1)
    double a;
    double m_h_hat_sq;
    double m_s_hat_sq;
    double lam_h_hat;
    double lam_s_hat;
    double lam_hs_hat;
    // Lattice-unit reference minima (for order parameter normalization)
    double phi0_hat_sq;
    double s0_hat_sq;
};

EFT3DParams compute_eft3d(const BenchmarkParams& bp, double T, double aT) {
    EFT3DParams p{};
    p.T = T;
    p.m_h3_sq = bp.mu_h_sq + bp.c_h * T * T;
    p.m_s3_sq = bp.mu_s_sq + bp.c_s * T * T;
    p.dm_h3_sq_dT = 2.0 * bp.c_h * T;
    p.dm_s3_sq_dT = 2.0 * bp.c_s * T;
    // Tree-level dimensional reduction matching of quartics
    p.lam_h3 = bp.lambda_h_4d * T;
    p.lam_s3 = bp.lambda_s_4d * T;
    p.lam_hs3 = bp.lambda_hs_4d * T;

    // 3D MS-bar renormalization scale mu_3 = T
    const double mu3 = T;
    const double a = aT / T;
    p.a = a;

    // Exact 1-loop tadpole linear counterterms for V = 1/2 m_h^2 |Phi|^2 + 1/4 lam_h |Phi|^4
    // + 1/2 m_s^2 s^2 + 1/4 lam_s s^4 + 1/2 lam_hs |Phi|^2 s^2
    const double dm_h_lin = -(SIGMA_OVER_4PI / a) * ((N_H + 2.0) * p.lam_h3 + p.lam_hs3);
    const double dm_s_lin = -(SIGMA_OVER_4PI / a) * (3.0 * p.lam_s3 + N_H * p.lam_hs3);

    // Exact 2-loop logarithmic sunset counterterms in 3D MS-bar
    const double log_term = std::log(6.0 / (a * mu3));
    const double inv_16pi2 = 1.0 / (16.0 * PI * PI);
    const double dm_h_log = -(2.0 * (N_H + 2.0) * p.lam_h3 * p.lam_h3 + 2.0 * p.lam_hs3 * p.lam_hs3)
                            * inv_16pi2 * log_term;
    const double dm_s_log = -(6.0 * p.lam_s3 * p.lam_s3 + 2.0 * N_H * p.lam_hs3 * p.lam_hs3)
                            * inv_16pi2 * log_term;

    const double m_h0_sq = p.m_h3_sq + dm_h_lin + dm_h_log;
    const double m_s0_sq = p.m_s3_sq + dm_s_lin + dm_s_log;

    p.m_h_hat_sq = a * a * m_h0_sq;
    p.m_s_hat_sq = a * a * m_s0_sq;
    p.lam_h_hat = a * p.lam_h3;
    p.lam_s_hat = a * p.lam_s3;
    p.lam_hs_hat = a * p.lam_hs3;

    // Tree-level minima in lattice units for order-parameter normalization
    const double mh_ref = (p.m_h3_sq < 0.0) ? -p.m_h3_sq : std::abs(p.m_h3_sq) + 1e-6;
    const double ms_ref = (p.m_s3_sq < 0.0) ? -p.m_s3_sq : std::abs(p.m_s3_sq) + 1e-6;
    p.phi0_hat_sq = (a * mh_ref) / p.lam_h3;
    p.s0_hat_sq = (a * ms_ref) / p.lam_s3;
    return p;
}

// 1-loop 3D Coleman-Weinberg potential in MS-bar (mu_3 = T) along the two axes
// and along the straight path connecting the minima (for perturbative baseline)
struct PerturbativeResult {
    double T_c;
    double phi_c_over_T;
    double s_c_over_T;
    double latent_heat_over_T4;
    double alpha_Tc;
    double sigma_over_T3;
    double T_n;
    double alpha_Tn;
    double beta_over_H;
    bool valid;
};

static inline double cw_3d_term(double m2) {
    // 3D 1-loop effective potential per real dof: -1/(12*pi) * (m2)^(3/2)
    return (m2 > 0.0) ? (-std::pow(m2, 1.5) / (12.0 * PI)) : 0.0;
}

double V3_1loop(const EFT3DParams& p, double phi, double s) {
    const double phi2 = phi * phi;
    const double s2 = s * s;
    const double V0 = 0.5 * p.m_h3_sq * phi2 + 0.25 * p.lam_h3 * phi2 * phi2
                    + 0.5 * p.m_s3_sq * s2 + 0.25 * p.lam_s3 * s2 * s2
                    + 0.5 * p.lam_hs3 * phi2 * s2;
    // Eigenvalues of the (N_H + 1) scalar mass matrix
    const double mG2 = p.m_h3_sq + p.lam_h3 * phi2 + p.lam_hs3 * s2;  // N_H - 1 = 3 Goldstones
    const double A = p.m_h3_sq + 3.0 * p.lam_h3 * phi2 + p.lam_hs3 * s2;
    const double B = p.m_s3_sq + 3.0 * p.lam_s3 * s2 + p.lam_hs3 * phi2;
    const double C = 2.0 * p.lam_hs3 * phi * s;
    const double disc = std::sqrt((A - B) * (A - B) + 4.0 * C * C);
    const double m1_2 = 0.5 * (A + B + disc);
    const double m2_2 = 0.5 * (A + B - disc);
    const double V1 = (N_H - 1.0) * cw_3d_term(mG2) + cw_3d_term(m1_2) + cw_3d_term(m2_2);
    return V0 + V1;
}

void find_axis_minima(const EFT3DParams& p, double& phi_min, double& V_h, double& s_min, double& V_s) {
    // Golden-section search along Higgs axis (s = 0)
    auto min_1d = [&](auto&& f, double hi) {
        const double gr = 0.6180339887498949;
        double a = 0.0, b = hi;
        double c = b - gr * (b - a), d = a + gr * (b - a);
        double fc = f(c), fd = f(d);
        for (int i = 0; i < 80; ++i) {
            if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = f(c); }
            else         { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = f(d); }
        }
        return 0.5 * (a + b);
    };
    const double phi_hi = 2.5 * std::sqrt(std::max(1.0, -p.m_h3_sq) / p.lam_h3);
    const double s_hi = 2.5 * std::sqrt(std::max(1.0, -p.m_s3_sq) / p.lam_s3);
    phi_min = min_1d([&](double x) { return V3_1loop(p, x, 0.0); }, phi_hi);
    V_h = V3_1loop(p, phi_min, 0.0);
    s_min = min_1d([&](double x) { return V3_1loop(p, 0.0, x); }, s_hi);
    V_s = V3_1loop(p, 0.0, s_min);
}

double compute_sigma_1loop_path(const EFT3DParams& p, double phi_min, double s_min, double V_eq) {
    // Compute 1D WKB surface tension along the elliptical ridge path connecting (phi_min, 0) -> (0, s_min)
    // and minimize over radial deformation parameter alpha_r in [0.35, 1.35]
    double best_sigma = std::numeric_limits<double>::infinity();
    const int n_theta = 400;
    for (int ir = 0; ir <= 20; ++ir) {
        const double alpha_r = 0.35 + 0.05 * ir;
        double sigma = 0.0;
        double prev_phi = phi_min, prev_s = 0.0;
        for (int i = 1; i <= n_theta; ++i) {
            const double th = (0.5 * PI) * (double(i) / n_theta);
            const double r = 1.0 + (alpha_r - 1.0) * std::sin(2.0 * th);
            const double phi = phi_min * r * std::cos(th);
            const double s = s_min * r * std::sin(th);
            const double ds = std::hypot(phi - prev_phi, s - prev_s);
            const double dV = std::max(0.0, V3_1loop(p, 0.5 * (phi + prev_phi), 0.5 * (s + prev_s)) - V_eq);
            sigma += std::sqrt(2.0 * dV) * ds;
            prev_phi = phi;
            prev_s = s;
        }
        if (sigma > 0.0 && sigma < best_sigma) best_sigma = sigma;
    }
    return best_sigma;
}

PerturbativeResult solve_perturbative(const BenchmarkParams& bp) {
    PerturbativeResult res{};
    res.valid = false;
    auto delta_V = [&](double T) {
        EFT3DParams p = compute_eft3d(bp, T, bp.aT);
        double pm, vh, sm, vs;
        find_axis_minima(p, pm, vh, sm, vs);
        return vh - vs;  // <0: Higgs phase favored, >0: Singlet phase favored
    };

    // Bracket T_c around T_c_tree
    double T_lo = 0.55 * bp.T_c_tree;
    double T_hi = 1.45 * bp.T_c_tree;
    double f_lo = delta_V(T_lo);
    double f_hi = delta_V(T_hi);
    if (f_lo * f_hi > 0.0) {
        // Scan wider grid
        double best_T = bp.T_c_tree;
        for (int i = 0; i <= 40; ++i) {
            double T = 0.35 * bp.T_c_tree + (1.4 * bp.T_c_tree) * (i / 40.0);
            double f = delta_V(T);
            if (i > 0 && f * f_lo <= 0.0) { T_hi = T; f_hi = f; T_lo = best_T; break; }
            f_lo = f;
            best_T = T;
        }
    }
    if (f_lo * f_hi > 0.0) return res;

    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (T_lo + T_hi);
        double fm = delta_V(mid);
        if (f_lo * fm <= 0.0) { T_hi = mid; f_hi = fm; }
        else                  { T_lo = mid; f_lo = fm; }
    }
    const double T_c = 0.5 * (T_lo + T_hi);
    const EFT3DParams pc = compute_eft3d(bp, T_c, bp.aT);
    double pm, vh, sm, vs;
    find_axis_minima(pc, pm, vh, sm, vs);
    const double V_eq = 0.5 * (vh + vs);

    // Latent heat via finite difference of Delta V / T^3: Delta epsilon / T_c^4 = (T/T^3) * d(Delta V/T^3)/dT...
    // Actually 4D pressure p = -T * V_3, so L/T^4 = (T / T^3) * d(Delta V_3)/dT
    const double dT = 0.002 * T_c;
    const double dV_dT = (delta_V(T_c + dT) - delta_V(T_c - dT)) / (2.0 * dT);
    const double L_over_T4 = -dV_dT / (T_c * T_c);  // positive if Higgs favored below T_c
    const double rho_rad_over_T4 = (PI * PI / 30.0) * G_STAR;
    const double alpha_Tc = std::abs(L_over_T4) / (3.0 * rho_rad_over_T4);
    const double sigma3 = compute_sigma_1loop_path(pc, pm, sm, V_eq);
    const double sigma_over_T3 = sigma3 / (T_c * T_c);

    // Thin-wall nucleation temperature T_n where S3/T = 16*pi*sigma3^3 / (3 * (Delta V3)^2) = 140
    auto S3_over_T_fn = [&](double T) {
        const double dv = delta_V(T);
        if (dv >= 0.0) return 1e30;
        const EFT3DParams pt = compute_eft3d(bp, T, bp.aT);
        double pmt, vht, smt, vst;
        find_axis_minima(pt, pmt, vht, smt, vst);
        const double sig = compute_sigma_1loop_path(pt, pmt, smt, 0.5 * (vht + vst));
        return (16.0 * PI * sig * sig * sig) / (3.0 * dv * dv);
    };

    double T_n = 0.90 * T_c;
    bool found_tn = false;
    double prev_T = T_c * 0.995;
    double prev_s = S3_over_T_fn(prev_T) - S3_OVER_T_NUC;
    for (int i = 1; i <= 120; ++i) {
        double T = T_c * (0.995 - 0.55 * (i / 120.0));
        double val = S3_over_T_fn(T) - S3_OVER_T_NUC;
        if (val <= 0.0 && prev_s > 0.0) {
            double a = T, b = prev_T;
            for (int it = 0; it < 40; ++it) {
                double m = 0.5 * (a + b);
                if (S3_over_T_fn(m) - S3_OVER_T_NUC <= 0.0) a = m;
                else b = m;
            }
            T_n = 0.5 * (a + b);
            found_tn = true;
            break;
        }
        prev_T = T;
        prev_s = val;
    }

    double beta_H = 0.0;
    double alpha_Tn = alpha_Tc;
    if (found_tn) {
        const double eps = 0.001 * T_n;
        const double dS_dT = (S3_over_T_fn(T_n + eps) - S3_over_T_fn(T_n - eps)) / (2.0 * eps);
        beta_H = T_n * dS_dT;
        const double dv_n = delta_V(T_n);
        const double dV_dT_n = (delta_V(T_n + eps) - delta_V(T_n - eps)) / (2.0 * eps);
        const double dp_n = -dv_n * T_n;  // Delta p = -T * Delta V_3
        const double de_n = dp_n - T_n * (T_n * (-dV_dT_n) + (-dv_n)); // L + Delta p
        const double eps_rel = std::abs(de_n) / (T_n * T_n * T_n * T_n);
        alpha_Tn = eps_rel / (3.0 * rho_rad_over_T4);
        (void)M_PL_RED;
    }

    res.T_c = T_c;
    res.phi_c_over_T = pm / std::sqrt(T_c);
    res.s_c_over_T = sm / std::sqrt(T_c);
    res.latent_heat_over_T4 = std::abs(L_over_T4);
    res.alpha_Tc = alpha_Tc;
    res.sigma_over_T3 = sigma_over_T3;
    res.T_n = found_tn ? T_n : 0.0;
    res.alpha_Tn = alpha_Tn;
    res.beta_over_H = beta_H;
    res.valid = true;
    return res;
}

// Lattice configuration (O(4) Higgs doublet + real singlet)
struct Lattice {
    int Lx, Ly, Lz, V;
    std::vector<double> phi;  // size 4*V
    std::vector<double> s;    // size V
    std::vector<int> xm, xp, ym, yp, zm, zp;
    double Oh;  // sum |Phi|^2
    double Os;  // sum s^2

    Lattice(int lx, int ly, int lz) : Lx(lx), Ly(ly), Lz(lz), V(lx * ly * lz),
        phi(4 * V, 0.0), s(V, 0.0),
        xm(V), xp(V), ym(V), yp(V), zm(V), zp(V), Oh(0.0), Os(0.0) {
        auto idx = [&](int x, int y, int z) {
            x = (x + Lx) % Lx;
            y = (y + Ly) % Ly;
            z = (z + Lz) % Lz;
            return (x * Ly + y) * Lz + z;
        };
        for (int x = 0; x < Lx; ++x)
            for (int y = 0; y < Ly; ++y)
                for (int z = 0; z < Lz; ++z) {
                    int i = idx(x, y, z);
                    xm[i] = idx(x - 1, y, z); xp[i] = idx(x + 1, y, z);
                    ym[i] = idx(x, y - 1, z); yp[i] = idx(x, y + 1, z);
                    zm[i] = idx(x, y, z - 1); zp[i] = idx(x, y, z + 1);
                }
    }

    void init_mixed(const EFT3DParams& p, Rng& rng) {
        const double phi0 = std::sqrt(std::max(1e-6, p.phi0_hat_sq));
        const double s0 = std::sqrt(std::max(1e-6, p.s0_hat_sq));
        Oh = 0.0;
        Os = 0.0;
        for (int x = 0; x < Lx; ++x) {
            for (int y = 0; y < Ly; ++y) {
                for (int z = 0; z < Lz; ++z) {
                    const int i = (x * Ly + y) * Lz + z;
                    if (z < Lz / 2) {
                        phi[4 * i + 0] = phi0 + 0.05 * rng.uniform_sym();
                        phi[4 * i + 1] = 0.05 * rng.uniform_sym();
                        phi[4 * i + 2] = 0.05 * rng.uniform_sym();
                        phi[4 * i + 3] = 0.05 * rng.uniform_sym();
                        s[i] = 0.05 * rng.uniform_sym();
                    } else {
                        for (int c = 0; c < 4; ++c) phi[4 * i + c] = 0.05 * rng.uniform_sym();
                        s[i] = s0 + 0.05 * rng.uniform_sym();
                    }
                    const double p2 = phi[4 * i] * phi[4 * i] + phi[4 * i + 1] * phi[4 * i + 1]
                                    + phi[4 * i + 2] * phi[4 * i + 2] + phi[4 * i + 3] * phi[4 * i + 3];
                    Oh += p2;
                    Os += s[i] * s[i];
                }
            }
        }
    }
};

struct MucaBins {
    int n_bins;
    double m_min, m_max, dm;
    std::vector<double> eta;  // log-weight: sampling probability ~ exp(-eta[bin])

    MucaBins(int nb, double lo, double hi) : n_bins(nb), m_min(lo), m_max(hi),
        dm((hi - lo) / nb), eta(nb, 0.0) {}

    inline int bin_of(double m) const {
        int b = static_cast<int>((m - m_min) / dm);
        if (b < 0) return 0;
        if (b >= n_bins) return n_bins - 1;
        return b;
    }
    inline double center(int b) const {
        return m_min + (b + 0.5) * dm;
    }
};

inline double order_param(double Oh, double Os, int V, double inv_phi0_sq, double inv_s0_sq) {
    return (Oh * inv_phi0_sq - Os * inv_s0_sq) / double(V);
}

// Single hybrid sweep: local Metropolis (with multicanonical weight) + O(4) overrelaxation
inline double muca_sweep(Lattice& lat, const EFT3DParams& p, const MucaBins& muca,
                         double step_phi, double step_s, Rng& rng,
                         double* acc_out, bool update_eta, double wl_f,
                         std::vector<double>* wl_hist) {
    const int V = lat.V;
    const double inv_V = 1.0 / double(V);
    const double inv_phi0_sq = 1.0 / std::max(1e-8, p.phi0_hat_sq);
    const double inv_s0_sq = 1.0 / std::max(1e-8, p.s0_hat_sq);

    const double mh2 = p.m_h_hat_sq;
    const double ms2 = p.m_s_hat_sq;
    const double lh = p.lam_h_hat;
    const double ls = p.lam_s_hat;
    const double lhs = p.lam_hs_hat;

    double m_cur = order_param(lat.Oh, lat.Os, V, inv_phi0_sq, inv_s0_sq);
    int b_cur = muca.bin_of(m_cur);
    uint64_t accepts = 0;
    uint64_t trials = 0;

    // 1. Local Metropolis update for Phi and s at every site
    for (int i = 0; i < V; ++i) {
        const int i4 = 4 * i;
        const int n0 = lat.xm[i], n1 = lat.xp[i], n2 = lat.ym[i];
        const int n3 = lat.yp[i], n4 = lat.zm[i], n5 = lat.zp[i];

        // Higgs doublet update
        const double p0 = lat.phi[i4], p1 = lat.phi[i4 + 1], p2 = lat.phi[i4 + 2], p3 = lat.phi[i4 + 3];
        const double old_p2 = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
        const double s_val = lat.s[i];
        const double s2 = s_val * s_val;

        const double np0 = p0 + step_phi * rng.uniform_sym();
        const double np1 = p1 + step_phi * rng.uniform_sym();
        const double np2 = p2 + step_phi * rng.uniform_sym();
        const double np3 = p3 + step_phi * rng.uniform_sym();
        const double new_p2 = np0 * np0 + np1 * np1 + np2 * np2 + np3 * np3;

        const double nb0 = lat.phi[4 * n0] + lat.phi[4 * n1] + lat.phi[4 * n2]
                         + lat.phi[4 * n3] + lat.phi[4 * n4] + lat.phi[4 * n5];
        const double nb1 = lat.phi[4 * n0 + 1] + lat.phi[4 * n1 + 1] + lat.phi[4 * n2 + 1]
                         + lat.phi[4 * n3 + 1] + lat.phi[4 * n4 + 1] + lat.phi[4 * n5 + 1];
        const double nb2 = lat.phi[4 * n0 + 2] + lat.phi[4 * n1 + 2] + lat.phi[4 * n2 + 2]
                         + lat.phi[4 * n3 + 2] + lat.phi[4 * n4 + 2] + lat.phi[4 * n5 + 2];
        const double nb3 = lat.phi[4 * n0 + 3] + lat.phi[4 * n1 + 3] + lat.phi[4 * n2 + 3]
                         + lat.phi[4 * n3 + 3] + lat.phi[4 * n4 + 3] + lat.phi[4 * n5 + 3];

        const double dp2 = new_p2 - old_p2;
        const double dS_phi = (3.0 + 0.5 * mh2) * dp2
                            - ((np0 - p0) * nb0 + (np1 - p1) * nb1 + (np2 - p2) * nb2 + (np3 - p3) * nb3)
                            + 0.25 * lh * (new_p2 * new_p2 - old_p2 * old_p2)
                            + 0.5 * lhs * dp2 * s2;

        const double new_m = m_cur + dp2 * inv_phi0_sq * inv_V;
        const int b_new = muca.bin_of(new_m);
        const double dE_eff = dS_phi + (muca.eta[b_new] - muca.eta[b_cur]);

        ++trials;
        if (dE_eff <= 0.0 || rng.uniform() < std::exp(-dE_eff)) {
            lat.phi[i4] = np0; lat.phi[i4 + 1] = np1; lat.phi[i4 + 2] = np2; lat.phi[i4 + 3] = np3;
            lat.Oh += dp2;
            m_cur = new_m;
            b_cur = b_new;
            ++accepts;
        }

        // Singlet update
        const double ns = s_val + step_s * rng.uniform_sym();
        const double ns2 = ns * ns;
        const double ds2 = ns2 - s2;
        const double nbs = lat.s[n0] + lat.s[n1] + lat.s[n2] + lat.s[n3] + lat.s[n4] + lat.s[n5];
        const double dS_s = (3.0 + 0.5 * ms2) * ds2
                          - (ns - s_val) * nbs
                          + 0.25 * ls * (ns2 * ns2 - s2 * s2)
                          + 0.5 * lhs * new_p2 * ds2;
        const double new_m2 = m_cur - ds2 * inv_s0_sq * inv_V;
        const int b_new2 = muca.bin_of(new_m2);
        const double dE_eff2 = dS_s + (muca.eta[b_new2] - muca.eta[b_cur]);

        ++trials;
        if (dE_eff2 <= 0.0 || rng.uniform() < std::exp(-dE_eff2)) {
            lat.s[i] = ns;
            lat.Os += ds2;
            m_cur = new_m2;
            b_cur = b_new2;
            ++accepts;
        }

        if (update_eta && wl_hist) {
            // Avoid mutating const via caller helper — handled outside when update_eta is true
            (*wl_hist)[b_cur] += 1.0;
        }
    }

    // 2. Microcanonical O(4) overrelaxation on Higgs doublet (preserves |Phi|^2, Oh, M, and V!)
    for (int i = 0; i < V; ++i) {
        const int i4 = 4 * i;
        const int n0 = lat.xm[i], n1 = lat.xp[i], n2 = lat.ym[i];
        const int n3 = lat.yp[i], n4 = lat.zm[i], n5 = lat.zp[i];
        const double nb0 = lat.phi[4 * n0] + lat.phi[4 * n1] + lat.phi[4 * n2]
                         + lat.phi[4 * n3] + lat.phi[4 * n4] + lat.phi[4 * n5];
        const double nb1 = lat.phi[4 * n0 + 1] + lat.phi[4 * n1 + 1] + lat.phi[4 * n2 + 1]
                         + lat.phi[4 * n3 + 1] + lat.phi[4 * n4 + 1] + lat.phi[4 * n5 + 1];
        const double nb2 = lat.phi[4 * n0 + 2] + lat.phi[4 * n1 + 2] + lat.phi[4 * n2 + 2]
                         + lat.phi[4 * n3 + 2] + lat.phi[4 * n4 + 2] + lat.phi[4 * n5 + 2];
        const double nb3 = lat.phi[4 * n0 + 3] + lat.phi[4 * n1 + 3] + lat.phi[4 * n2 + 3]
                         + lat.phi[4 * n3 + 3] + lat.phi[4 * n4 + 3] + lat.phi[4 * n5 + 3];
        const double nb2_sum = nb0 * nb0 + nb1 * nb1 + nb2 * nb2 + nb3 * nb3;
        if (nb2_sum > 1e-18) {
            const double dot = lat.phi[i4] * nb0 + lat.phi[i4 + 1] * nb1
                             + lat.phi[i4 + 2] * nb2 + lat.phi[i4 + 3] * nb3;
            const double coeff = 2.0 * dot / nb2_sum;
            lat.phi[i4]     = coeff * nb0 - lat.phi[i4];
            lat.phi[i4 + 1] = coeff * nb1 - lat.phi[i4 + 1];
            lat.phi[i4 + 2] = coeff * nb2 - lat.phi[i4 + 2];
            lat.phi[i4 + 3] = coeff * nb3 - lat.phi[i4 + 3];
        }
    }

    (void)wl_f;
    if (acc_out) *acc_out = double(accepts) / double(trials);
    return m_cur;
}

// Recompute exact Oh, Os periodically to eliminate floating-point drift
void recompute_ops(Lattice& lat) {
    double oh = 0.0, os = 0.0;
    for (int i = 0; i < lat.V; ++i) {
        const int i4 = 4 * i;
        oh += lat.phi[i4] * lat.phi[i4] + lat.phi[i4 + 1] * lat.phi[i4 + 1]
            + lat.phi[i4 + 2] * lat.phi[i4 + 2] + lat.phi[i4 + 3] * lat.phi[i4 + 3];
        os += lat.s[i] * lat.s[i];
    }
    lat.Oh = oh;
    lat.Os = os;
}

struct ChainResult {
    std::vector<double> hist_log_w;  // accumulated unweighted exp(eta[b]) per bin
    std::vector<double> hist_Oh;     // accumulated exp(eta[b]) * Oh per bin
    std::vector<double> hist_Os;     // accumulated exp(eta[b]) * Os per bin
    std::vector<double> hist_count;  // raw visit count per bin
    // Also store compressed sample arrays for exact Ferrenberg-Swendsen T-reweighting
    std::vector<double> sample_M;
    std::vector<double> sample_Oh;
    std::vector<double> sample_Os;
    std::vector<double> sample_eta;
    int round_trips = 0;
    double mean_acc = 0.0;
};

struct ReweightObservables {
    double log_P_h;      // log total weight in M > 0
    double log_P_s;      // log total weight in M < 0
    double log_P_max_h;  // peak log P(M) for M > 0
    double log_P_max_s;  // peak log P(M) for M < 0
    double log_P_min;    // valley log P(M) between peaks
    double avg_Oh_h;
    double avg_Os_h;
    double avg_Oh_s;
    double avg_Os_s;
    std::vector<double> log_P_bin;
};

static inline double logsumexp(double a, double b) {
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    if (a > b) return a + std::log1p(std::exp(b - a));
    return b + std::log1p(std::exp(a - b));
}

ReweightObservables evaluate_reweighted(const std::vector<const ChainResult*>& chains,
                                        const MucaBins& muca,
                                        double d_mh_hat_sq, double d_ms_hat_sq) {
    const int nb = muca.n_bins;
    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> log_P(nb, neg_inf);
    // Compute shift for numerical stability
    double max_lw = neg_inf;
    for (const ChainResult* ch : chains) {
        const size_t ns = ch->sample_M.size();
        for (size_t k = 0; k < ns; ++k) {
            const double lw = ch->sample_eta[k] - 0.5 * d_mh_hat_sq * ch->sample_Oh[k]
                                                - 0.5 * d_ms_hat_sq * ch->sample_Os[k];
            if (lw > max_lw) max_lw = lw;
        }
    }
    double w_h = 0.0, w_s = 0.0;
    double oh_h = 0.0, os_h = 0.0, oh_s = 0.0, os_s = 0.0;
    for (const ChainResult* ch : chains) {
        const size_t ns = ch->sample_M.size();
        for (size_t k = 0; k < ns; ++k) {
            const double m = ch->sample_M[k];
            const double lw = ch->sample_eta[k] - 0.5 * d_mh_hat_sq * ch->sample_Oh[k]
                                                - 0.5 * d_ms_hat_sq * ch->sample_Os[k];
            const double w = std::exp(lw - max_lw);
            const int b = muca.bin_of(m);
            log_P[b] = logsumexp(log_P[b], lw - max_lw);
            if (m >= 0.0) {
                w_h += w;
                oh_h += w * ch->sample_Oh[k];
                os_h += w * ch->sample_Os[k];
            } else {
                w_s += w;
                oh_s += w * ch->sample_Oh[k];
                os_s += w * ch->sample_Os[k];
            }
        }
    }
    ReweightObservables obs{};
    obs.log_P_h = (w_h > 0.0) ? std::log(w_h) : neg_inf;
    obs.log_P_s = (w_s > 0.0) ? std::log(w_s) : neg_inf;
    obs.avg_Oh_h = (w_h > 0.0) ? (oh_h / w_h) : 0.0;
    obs.avg_Os_h = (w_h > 0.0) ? (os_h / w_h) : 0.0;
    obs.avg_Oh_s = (w_s > 0.0) ? (oh_s / w_s) : 0.0;
    obs.avg_Os_s = (w_s > 0.0) ? (os_s / w_s) : 0.0;
    obs.log_P_bin = log_P;

    int b_max_h = nb / 2, b_max_s = 0;
    obs.log_P_max_h = neg_inf;
    obs.log_P_max_s = neg_inf;
    for (int b = 0; b < nb; ++b) {
        if (muca.center(b) >= 0.0) {
            if (log_P[b] > obs.log_P_max_h) { obs.log_P_max_h = log_P[b]; b_max_h = b; }
        } else {
            if (log_P[b] > obs.log_P_max_s) { obs.log_P_max_s = log_P[b]; b_max_s = b; }
        }
    }
    obs.log_P_min = obs.log_P_max_h;
    const int lo = std::min(b_max_s, b_max_h);
    const int hi = std::max(b_max_s, b_max_h);
    for (int b = lo; b <= hi; ++b) {
        if (log_P[b] > neg_inf / 2 && log_P[b] < obs.log_P_min) obs.log_P_min = log_P[b];
    }
    return obs;
}

struct LatticeAnalysis {
    double T_c = 0.0;
    double dOh_over_V = 0.0;
    double dOs_over_V = 0.0;
    double latent_heat_over_T4 = 0.0;
    double alpha_Tc = 0.0;
    double sigma_over_T3 = 0.0;
    double T_n = 0.0;
    double beta_over_H = 0.0;
    double barrier_log = 0.0;
    bool valid = false;
};

LatticeAnalysis analyze_subset(const BenchmarkParams& bp, const EFT3DParams& p_sim,
                               const std::vector<const ChainResult*>& chains,
                               const MucaBins& muca) {
    LatticeAnalysis out{};
    const double dT_max = 0.25 * p_sim.T;
    auto dm_for_T = [&](double T, double& dmh, double& dms) {
        const EFT3DParams pt = compute_eft3d(bp, T, bp.aT);
        // Keep lattice spacing a = a_sim fixed while reweighting in bare mass parameters
        const double a = p_sim.a;
        dmh = a * a * (pt.m_h3_sq - p_sim.m_h3_sq);
        dms = a * a * (pt.m_s3_sq - p_sim.m_s3_sq);
    };

    auto eq_weight_fn = [&](double T) {
        double dmh, dms;
        dm_for_T(T, dmh, dms);
        auto o = evaluate_reweighted(chains, muca, dmh, dms);
        return o.log_P_h - o.log_P_s;  // >0 Higgs favored, <0 Singlet favored
    };

    double T_lo = p_sim.T - dT_max;
    double T_hi = p_sim.T + dT_max;
    double f_lo = eq_weight_fn(T_lo);
    double f_hi = eq_weight_fn(T_hi);
    if (f_lo * f_hi > 0.0) {
        // Fallback: use simulated temperature directly if bracket wasn't crossed
        T_lo = p_sim.T;
        T_hi = p_sim.T;
    } else {
        for (int it = 0; it < 40; ++it) {
            double mid = 0.5 * (T_lo + T_hi);
            double fm = eq_weight_fn(mid);
            if (f_lo * fm <= 0.0) { T_hi = mid; f_hi = fm; }
            else                  { T_lo = mid; f_lo = fm; }
        }
    }
    const double T_c = 0.5 * (T_lo + T_hi);
    double dmh_c, dms_c;
    dm_for_T(T_c, dmh_c, dms_c);
    const auto obs = evaluate_reweighted(chains, muca, dmh_c, dms_c);
    const EFT3DParams pc = compute_eft3d(bp, T_c, bp.aT);
    const double a = p_sim.a;
    const double V = double(bp.Lx * bp.Ly * bp.Lz);

    // Physical discontinuities: Delta<|Phi|^2> = dOh / (V * a)
    const double dOh = obs.avg_Oh_h - obs.avg_Oh_s;
    const double dOs = obs.avg_Os_h - obs.avg_Os_s;
    const double dphi2_phys = dOh / (V * a);
    const double ds2_phys = dOs / (V * a);

    // Latent heat: L/T_c^4 = 0.5 * (dm_h3^2/dT * d<|Phi|^2> + dm_s3^2/dT * d<s^2>) / T_c^3
    const double L_over_T4 = 0.5 * (pc.dm_h3_sq_dT * dphi2_phys + pc.dm_s3_sq_dT * ds2_phys)
                           / (T_c * T_c * T_c);
    const double rho_rad_over_T4 = (PI * PI / 30.0) * G_STAR;
    const double alpha_Tc = std::abs(L_over_T4) / (3.0 * rho_rad_over_T4);

    // Interface tension from multicanonical probability barrier in elongated box (2 planar interfaces)
    const double log_peak_avg = 0.5 * (obs.log_P_max_h + obs.log_P_max_s);
    const double barrier = std::max(0.0, log_peak_avg - obs.log_P_min);
    const double area_phys = double(bp.Lx * bp.Ly) * a * a;
    const double sigma_over_T3 = (barrier / (2.0 * area_phys)) / (T_c * T_c);

    // Lattice-anchored thin-wall nucleation estimate using nonperturbative (sigma, L, T_c)
    // Delta p(T) / T^4 ~ (L/T_c^4) * (1 - T/T_c)
    const double sigma_3 = sigma_over_T3 * T_c * T_c;
    double T_n = 0.0, beta_H = 0.0;
    if (sigma_over_T3 > 1e-6 && std::abs(L_over_T4) > 1e-6) {
        // S3/T = 16*pi*sigma^3 / (3 * (L * (1 - T/T_c))^2) = 140
        const double eta_n = std::sqrt((16.0 * PI * std::pow(sigma_over_T3, 3))
                                       / (3.0 * S3_OVER_T_NUC * L_over_T4 * L_over_T4));
        if (eta_n < 0.85) {
            T_n = T_c * (1.0 - eta_n);
            // d(S3/T)/dT = 2 * (S3/T) / (T_c - T_n) => beta/H* = T_n * 2 * 140 / (T_c - T_n)
            beta_H = 2.0 * S3_OVER_T_NUC * (T_n / (T_c - T_n));
        }
    }
    (void)sigma_3;

    out.T_c = T_c;
    out.dOh_over_V = dOh / V;
    out.dOs_over_V = dOs / V;
    out.latent_heat_over_T4 = std::abs(L_over_T4);
    out.alpha_Tc = alpha_Tc;
    out.sigma_over_T3 = sigma_over_T3;
    out.T_n = T_n;
    out.beta_over_H = beta_H;
    out.barrier_log = barrier;
    out.valid = (barrier > 0.0) || (std::abs(dOh) > 0.0);
    return out;
}

BenchmarkParams build_benchmark(int task_id, bool smoke) {
    // 4 portal couplings x 4 lattice geometries/spacings = 16 array tasks
    const std::array<double, 4> lam_hs_grid = {0.65, 0.90, 1.20, 1.60};
    const std::array<int, 4> Lxy_grid = {16, 20, 24, 32};
    const std::array<int, 4> Lz_grid  = {32, 40, 48, 64};
    const std::array<double, 4> aT_grid = {1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0};

    const int b_idx = std::clamp(task_id / 4, 0, 3);
    const int g_idx = std::clamp(task_id % 4, 0, 3);

    BenchmarkParams bp{};
    bp.lambda_h_4d = LAMBDA_H_4D;
    bp.lambda_s_4d = 0.50;
    bp.lambda_hs_4d = lam_hs_grid[b_idx];
    bp.mu_h_sq = -0.5 * M_H * M_H;  // -7825.005 GeV^2
    // Exact 1-loop high-T thermal mass coefficients in our potential convention
    bp.c_h = (3.0 * G_SU2 * G_SU2 + GP_U1 * GP_U1) / 16.0
           + 0.25 * Y_TOP * Y_TOP
           + 0.5 * bp.lambda_h_4d
           + bp.lambda_hs_4d / 12.0;
    bp.c_s = 0.25 * bp.lambda_s_4d + bp.lambda_hs_4d / 3.0;

    // Fix tree-level coexistence temperature T_c_tree = 95 GeV so that
    // m_h^2(T_c) < 0, m_s^2(T_c) < 0, EW vacuum is global min at T=0,
    // and lambda_hs > sqrt(lambda_h * lambda_s) ~ 0.254 gives a strong barrier.
    bp.T_c_tree = 95.0;
    const double mh2_tc = bp.mu_h_sq + bp.c_h * bp.T_c_tree * bp.T_c_tree;
    const double ms2_tc = -std::sqrt(bp.lambda_s_4d / bp.lambda_h_4d) * (-mh2_tc);
    bp.mu_s_sq = ms2_tc - bp.c_s * bp.T_c_tree * bp.T_c_tree;
    bp.m_s_phys_T0 = std::sqrt(std::max(0.0, bp.mu_s_sq + bp.lambda_hs_4d * V_EW * V_EW));
    bp.d_EW_ratio_T0 = ((bp.mu_h_sq * bp.mu_h_sq) / bp.lambda_h_4d)
                     / ((bp.mu_s_sq * bp.mu_s_sq) / bp.lambda_s_4d);

    std::ostringstream oss;
    oss << "xSM_lhs" << std::fixed << std::setprecision(2) << bp.lambda_hs_4d
        << "_g" << g_idx;
    bp.label = oss.str();

    if (smoke) {
        bp.Lx = 6; bp.Ly = 6; bp.Lz = 10;
        bp.aT = 0.35;
        bp.n_wl_sweeps = 60;
        bp.n_eq_sweeps = 40;
        bp.n_prod_sweeps = 120;
        bp.n_bins = 24;
    } else {
        bp.Lx = Lxy_grid[g_idx];
        bp.Ly = Lxy_grid[g_idx];
        bp.Lz = Lz_grid[g_idx];
        bp.aT = aT_grid[g_idx];
        // Scale sweep budget with lattice volume so all 16 tasks finish well within walltime
        const int vol_scale = (g_idx == 0) ? 18000 : (g_idx == 1) ? 12000 : (g_idx == 2) ? 8000 : 4000;
        bp.n_wl_sweeps = vol_scale / 2;
        bp.n_eq_sweeps = vol_scale / 6;
        bp.n_prod_sweeps = vol_scale;
        bp.n_bins = 64;
    }
    return bp;
}

double jackknife_err(double full, const std::vector<double>& loo) {
    const size_t n = loo.size();
    if (n < 2) return 0.0;
    double mean = std::accumulate(loo.begin(), loo.end(), 0.0) / double(n);
    double sum2 = 0.0;
    for (double v : loo) sum2 += (v - mean) * (v - mean);
    (void)full;
    return std::sqrt(((double(n) - 1.0) / double(n)) * sum2);
}

}  // namespace

int main(int argc, char** argv) {
    int task_id = 0;
    bool smoke = false;
    std::string out_path = "";

    if (const char* env_tid = std::getenv("ARRAY_TASK_ID")) {
        task_id = std::atoi(env_tid);
    }
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--smoke") smoke = true;
        else if (arg == "--task-id" && i + 1 < argc) task_id = std::atoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    if (out_path.empty()) {
        if (smoke) out_path = "smoke_results.json";
        else out_path = "results_" + std::to_string(task_id) + ".json";
    }

    const auto t0 = std::chrono::steady_clock::now();
    const BenchmarkParams bp = build_benchmark(task_id, smoke);
    const PerturbativeResult pert = solve_perturbative(bp);

    const double T_sim = pert.valid ? pert.T_c : bp.T_c_tree;
    const EFT3DParams p_sim = compute_eft3d(bp, T_sim, bp.aT);

    int n_threads = 1;
#ifdef _OPENMP
    if (smoke) omp_set_num_threads(std::min(4, omp_get_max_threads()));
    n_threads = omp_get_max_threads();
#endif

    // Stage 1: Learn multicanonical weight eta(M) via Wang-Landau recursion on a single chain
    MucaBins muca(bp.n_bins, -1.6, 1.6);
    {
        Lattice lat_wl(bp.Lx, bp.Ly, bp.Lz);
        Rng rng_wl(0xC0FFEE12345678ULL + uint64_t(task_id) * 99991ULL);
        lat_wl.init_mixed(p_sim, rng_wl);

        double step_phi = 0.25 * std::sqrt(std::max(1e-4, p_sim.phi0_hat_sq));
        double step_s   = 0.35 * std::sqrt(std::max(1e-4, p_sim.s0_hat_sq));
        std::vector<double> wl_hist(bp.n_bins, 0.0);
        double wl_f = 0.5;
        const int wl_iters = smoke ? 3 : 6;
        const int sweeps_per_iter = std::max(10, bp.n_wl_sweeps / wl_iters);

        for (int it = 0; it < wl_iters; ++it) {
            std::fill(wl_hist.begin(), wl_hist.end(), 0.0);
            double acc_sum = 0.0;
            for (int sw = 0; sw < sweeps_per_iter; ++sw) {
                double acc = 0.0;
                const double m = muca_sweep(lat_wl, p_sim, muca, step_phi, step_s, rng_wl, &acc, false, 0.0, nullptr);
                acc_sum += acc;
                const int b = muca.bin_of(m);
                muca.eta[b] += wl_f;
                wl_hist[b] += 1.0;
                if ((sw + 1) % 20 == 0) {
                    // Tune step size lightly during first iteration
                    if (it == 0) {
                        const double a_avg = acc_sum / 20.0;
                        acc_sum = 0.0;
                        if (a_avg < 0.35) { step_phi *= 0.88; step_s *= 0.88; }
                        else if (a_avg > 0.60) { step_phi *= 1.12; step_s *= 1.12; }
                    }
                    recompute_ops(lat_wl);
                }
            }
            // Shift eta so min = 0 and reduce wl_f
            const double min_eta = *std::min_element(muca.eta.begin(), muca.eta.end());
            for (double& e : muca.eta) e -= min_eta;
            // Clamp extreme unvisited tails for numerical stability
            const double max_allowed = 250.0;
            for (double& e : muca.eta) e = std::min(e, max_allowed);
            wl_f *= 0.5;
        }
    }

    // Stage 2: Parallel independent Markov chains with frozen multicanonical weights (exact detailed balance!)
    const int n_chains = smoke ? 4 : n_threads;
    std::vector<ChainResult> chains(n_chains);
    const double step_phi_prod = 0.25 * std::sqrt(std::max(1e-4, p_sim.phi0_hat_sq));
    const double step_s_prod   = 0.35 * std::sqrt(std::max(1e-4, p_sim.s0_hat_sq));
    const int sample_stride = smoke ? 1 : std::max(1, bp.n_prod_sweeps / 500);

    #pragma omp parallel for schedule(static) num_threads(n_chains)
    for (int c = 0; c < n_chains; ++c) {
        ChainResult& cr = chains[c];
        cr.hist_log_w.assign(bp.n_bins, 0.0);
        cr.hist_Oh.assign(bp.n_bins, 0.0);
        cr.hist_Os.assign(bp.n_bins, 0.0);
        cr.hist_count.assign(bp.n_bins, 0.0);

        Lattice lat(bp.Lx, bp.Ly, bp.Lz);
        Rng rng(0xDEADBEEFCAFEBABEULL + uint64_t(task_id) * 1000003ULL + uint64_t(c) * 7919ULL);
        lat.init_mixed(p_sim, rng);

        // Equilibrate
        for (int sw = 0; sw < bp.n_eq_sweeps; ++sw) {
            muca_sweep(lat, p_sim, muca, step_phi_prod, step_s_prod, rng, nullptr, false, 0.0, nullptr);
            if ((sw + 1) % 50 == 0) recompute_ops(lat);
        }

        // Production sampling
        int last_phase = 0;  // -1 singlet, +1 higgs
        double acc_sum = 0.0;
        for (int sw = 0; sw < bp.n_prod_sweeps; ++sw) {
            double acc = 0.0;
            const double m = muca_sweep(lat, p_sim, muca, step_phi_prod, step_s_prod, rng, &acc, false, 0.0, nullptr);
            acc_sum += acc;
            const int b = muca.bin_of(m);
            cr.hist_count[b] += 1.0;

            if (m < -0.25) {
                if (last_phase == 1) ++cr.round_trips;
                last_phase = -1;
            } else if (m > 0.25) {
                if (last_phase == -1) ++cr.round_trips;
                last_phase = 1;
            }

            if ((sw + 1) % sample_stride == 0) {
                cr.sample_M.push_back(m);
                cr.sample_Oh.push_back(lat.Oh);
                cr.sample_Os.push_back(lat.Os);
                cr.sample_eta.push_back(muca.eta[b]);
            }
            if ((sw + 1) % 50 == 0) recompute_ops(lat);
        }
        cr.mean_acc = acc_sum / double(bp.n_prod_sweeps);
    }

    // Stage 3: Full analysis + leave-one-chain-out Jackknife errors
    std::vector<const ChainResult*> all_ptrs;
    all_ptrs.reserve(n_chains);
    int total_round_trips = 0;
    double mean_acc = 0.0;
    for (int c = 0; c < n_chains; ++c) {
        all_ptrs.push_back(&chains[c]);
        total_round_trips += chains[c].round_trips;
        mean_acc += chains[c].mean_acc;
    }
    mean_acc /= double(n_chains);

    const LatticeAnalysis full = analyze_subset(bp, p_sim, all_ptrs, muca);

    const int jk_groups = std::min(n_chains, 16);
    std::vector<double> jk_Tc, jk_alpha, jk_sigma, jk_L, jk_Tn, jk_beta;
    if (jk_groups >= 2) {
        for (int g = 0; g < jk_groups; ++g) {
            std::vector<const ChainResult*> sub;
            for (int c = 0; c < n_chains; ++c) {
                if ((c % jk_groups) != g) sub.push_back(&chains[c]);
            }
            const LatticeAnalysis a = analyze_subset(bp, p_sim, sub, muca);
            jk_Tc.push_back(a.T_c);
            jk_alpha.push_back(a.alpha_Tc);
            jk_sigma.push_back(a.sigma_over_T3);
            jk_L.push_back(a.latent_heat_over_T4);
            jk_Tn.push_back(a.T_n);
            jk_beta.push_back(a.beta_over_H);
        }
    }

    const double err_Tc    = jackknife_err(full.T_c, jk_Tc);
    const double err_alpha = jackknife_err(full.alpha_Tc, jk_alpha);
    const double err_sigma = jackknife_err(full.sigma_over_T3, jk_sigma);
    const double err_L     = jackknife_err(full.latent_heat_over_T4, jk_L);
    const double err_Tn    = jackknife_err(full.T_n, jk_Tn);
    const double err_beta  = jackknife_err(full.beta_over_H, jk_beta);

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Write structured JSON output
    std::ofstream ofs(out_path);
    ofs << std::setprecision(10);
    ofs << "{\n";
    ofs << "  \"pc\": \"PC-012168\",\n";
    ofs << "  \"task_id\": " << task_id << ",\n";
    ofs << "  \"smoke\": " << (smoke ? "true" : "false") << ",\n";
    ofs << "  \"label\": \"" << bp.label << "\",\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"threads\": " << n_chains << ",\n";
    ofs << "  \"parameters\": {\n";
    ofs << "    \"lambda_h_4d\": " << bp.lambda_h_4d << ",\n";
    ofs << "    \"lambda_s_4d\": " << bp.lambda_s_4d << ",\n";
    ofs << "    \"lambda_hs_4d\": " << bp.lambda_hs_4d << ",\n";
    ofs << "    \"mu_h_sq\": " << bp.mu_h_sq << ",\n";
    ofs << "    \"mu_s_sq\": " << bp.mu_s_sq << ",\n";
    ofs << "    \"c_h\": " << bp.c_h << ",\n";
    ofs << "    \"c_s\": " << bp.c_s << ",\n";
    ofs << "    \"T_c_tree_GeV\": " << bp.T_c_tree << ",\n";
    ofs << "    \"m_s_phys_T0_GeV\": " << bp.m_s_phys_T0 << ",\n";
    ofs << "    \"EW_global_min_ratio\": " << bp.d_EW_ratio_T0 << ",\n";
    ofs << "    \"Lx\": " << bp.Lx << ", \"Ly\": " << bp.Ly << ", \"Lz\": " << bp.Lz << ",\n";
    ofs << "    \"aT\": " << bp.aT << ",\n";
    ofs << "    \"n_wl_sweeps\": " << bp.n_wl_sweeps << ",\n";
    ofs << "    \"n_eq_sweeps\": " << bp.n_eq_sweeps << ",\n";
    ofs << "    \"n_prod_sweeps_per_chain\": " << bp.n_prod_sweeps << "\n";
    ofs << "  },\n";
    ofs << "  \"perturbative_3d_1loop\": {\n";
    ofs << "    \"valid\": " << (pert.valid ? "true" : "false") << ",\n";
    ofs << "    \"T_c_GeV\": " << pert.T_c << ",\n";
    ofs << "    \"phi_c_over_T\": " << pert.phi_c_over_T << ",\n";
    ofs << "    \"s_c_over_T\": " << pert.s_c_over_T << ",\n";
    ofs << "    \"latent_heat_over_T4\": " << pert.latent_heat_over_T4 << ",\n";
    ofs << "    \"alpha_Tc\": " << pert.alpha_Tc << ",\n";
    ofs << "    \"sigma_over_T3\": " << pert.sigma_over_T3 << ",\n";
    ofs << "    \"T_n_GeV\": " << pert.T_n << ",\n";
    ofs << "    \"alpha_Tn\": " << pert.alpha_Tn << ",\n";
    ofs << "    \"beta_over_H\": " << pert.beta_over_H << "\n";
    ofs << "  },\n";
    ofs << "  \"lattice_3d_nonperturbative\": {\n";
    ofs << "    \"valid\": " << (full.valid ? "true" : "false") << ",\n";
    ofs << "    \"T_sim_GeV\": " << T_sim << ",\n";
    ofs << "    \"T_c_GeV\": " << full.T_c << ", \"T_c_err\": " << err_Tc << ",\n";
    ofs << "    \"dOh_over_V\": " << full.dOh_over_V << ",\n";
    ofs << "    \"dOs_over_V\": " << full.dOs_over_V << ",\n";
    ofs << "    \"latent_heat_over_T4\": " << full.latent_heat_over_T4 << ", \"latent_heat_err\": " << err_L << ",\n";
    ofs << "    \"alpha_Tc\": " << full.alpha_Tc << ", \"alpha_Tc_err\": " << err_alpha << ",\n";
    ofs << "    \"sigma_over_T3\": " << full.sigma_over_T3 << ", \"sigma_over_T3_err\": " << err_sigma << ",\n";
    ofs << "    \"barrier_log\": " << full.barrier_log << ",\n";
    ofs << "    \"T_n_GeV\": " << full.T_n << ", \"T_n_err\": " << err_Tn << ",\n";
    ofs << "    \"beta_over_H\": " << full.beta_over_H << ", \"beta_over_H_err\": " << err_beta << ",\n";
    ofs << "    \"mean_acceptance\": " << mean_acc << ",\n";
    ofs << "    \"total_round_trips\": " << total_round_trips << ",\n";
    ofs << "    \"total_samples\": " << (n_chains * int(chains[0].sample_M.size())) << "\n";
    ofs << "  },\n";
    ofs << "  \"ratios_lat_over_pert\": {\n";
    ofs << "    \"T_c\": " << (pert.T_c > 0 ? full.T_c / pert.T_c : 0.0) << ",\n";
    ofs << "    \"alpha_Tc\": " << (pert.alpha_Tc > 0 ? full.alpha_Tc / pert.alpha_Tc : 0.0) << ",\n";
    ofs << "    \"sigma_over_T3\": " << (pert.sigma_over_T3 > 0 ? full.sigma_over_T3 / pert.sigma_over_T3 : 0.0) << ",\n";
    ofs << "    \"T_n\": " << (pert.T_n > 0 ? full.T_n / pert.T_n : 0.0) << ",\n";
    ofs << "    \"beta_over_H\": " << (pert.beta_over_H > 0 ? full.beta_over_H / pert.beta_over_H : 0.0) << "\n";
    ofs << "  }\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "[PC-012168] " << bp.label
              << " L=" << bp.Lx << "x" << bp.Ly << "x" << bp.Lz
              << " aT=" << bp.aT
              << " T_c(pert)=" << pert.T_c << " T_c(lat)=" << full.T_c << "+/-" << err_Tc
              << " alpha(pert)=" << pert.alpha_Tc << " alpha(lat)=" << full.alpha_Tc
              << " sigma(pert)=" << pert.sigma_over_T3 << " sigma(lat)=" << full.sigma_over_T3
              << " acc=" << mean_acc << " rt=" << total_round_trips
              << " time=" << elapsed << "s -> " << out_path << "\n";
    return 0;
}
