#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "msa.hpp"

namespace sylvaml {

static constexpr int NUM_CATS = 4;

// Exact published Le & Gascuel (2008) LG amino acid empirical model
// Order: A R N D C Q E G H I L K M F P S T W Y V
inline const double LG_FREQS[20] = {
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147
};

inline const double LG_EXCH_LOWER[190] = {
    // R (1)
    0.425093,
    // N (2)
    0.276818, 0.751878,
    // D (3)
    0.395144, 0.123954, 5.076149,
    // C (4)
    2.489084, 0.534551, 0.528768, 0.062556,
    // Q (5)
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    // E (6)
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    // G (7)
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    // H (8)
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    // I (9)
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    // L (10)
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    // K (11)
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    // M (12)
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    // F (13)
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    // P (14)
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    // S (15)
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    // T (16)
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    // W (17)
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    // Y (18)
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    // V (19)
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313
};

// Regularized lower incomplete gamma P(a, x) = (1/Gamma(a)) * int_0^x t^{a-1} e^{-t} dt
inline double gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    double gln = std::lgamma(a);
    if (x < a + 1.0) {
        // Series representation
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 500; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
        }
        double val = sum * std::exp(-x + a * std::log(x) - gln);
        return std::clamp(val, 0.0, 1.0);
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        constexpr double FPMIN = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 500; ++i) {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::fabs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-15) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return std::clamp(1.0 - q, 0.0, 1.0);
    }
}

// Inverse of P(a, x) = p for p in (0, 1), safeguarded Newton + bisection
inline double gamma_p_inv(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1e300;
    double gln = std::lgamma(a);
    // Initial guess
    double x;
    if (a > 1.0) {
        // Wilson-Hilferty approximation
        double z;
        // Rough inverse normal for p in {0.25, 0.5, 0.75} or general p
        double t = (p < 0.5) ? std::sqrt(-2.0 * std::log(p)) : std::sqrt(-2.0 * std::log(1.0 - p));
        z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) /
                    (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
        if (p < 0.5) z = -z;
        double wh = 1.0 - 1.0 / (9.0 * a) + z / std::sqrt(9.0 * a);
        x = (wh > 0.0) ? a * wh * wh * wh : a * 0.1;
    } else {
        double t = 1.0 - a * (0.253 + a * 0.12);
        if (p < t) x = std::pow(p / t, 1.0 / a);
        else x = 1.0 - std::log(1.0 - (p - t) / (1.0 - t));
    }
    x = std::max(x, 1e-15);

    // Bracket [lo, hi]
    double lo = 0.0, hi = x;
    while (gamma_p(a, hi) < p) {
        lo = hi;
        hi *= 2.0;
        if (hi > 1e100) break;
    }
    if (lo == 0.0) {
        lo = x;
        while (gamma_p(a, lo) > p && lo > 1e-300) {
            hi = lo;
            lo *= 0.5;
        }
    }
    x = 0.5 * (lo + hi);

    for (int iter = 0; iter < 100; ++iter) {
        double fx = gamma_p(a, x) - p;
        if (fx < 0.0) lo = x;
        else hi = x;
        if (std::fabs(fx) < 1e-14 || (hi - lo) <= 1e-14 * std::max(1.0, x)) break;
        double pdf = std::exp((a - 1.0) * std::log(x) - x - gln);
        if (pdf > 1e-300) {
            double xnew = x - fx / pdf;
            if (xnew > lo && xnew < hi) {
                x = xnew;
                continue;
            }
        }
        x = 0.5 * (lo + hi);
    }
    return x;
}

// Yang (1994) discrete Gamma category means for K categories
inline void compute_gamma_rates(double alpha, std::array<double, NUM_CATS>& rates) {
    alpha = std::clamp(alpha, 0.02, 100.0);
    std::array<double, NUM_CATS + 1> cdf_ap1;
    cdf_ap1[0] = 0.0;
    cdf_ap1[NUM_CATS] = 1.0;
    for (int g = 1; g < NUM_CATS; ++g) {
        double p = static_cast<double>(g) / static_cast<double>(NUM_CATS);
        double x = gamma_p_inv(alpha, p); // x = alpha * cutpoint
        cdf_ap1[g] = gamma_p(alpha + 1.0, x);
    }
    double sum = 0.0;
    for (int g = 0; g < NUM_CATS; ++g) {
        rates[g] = static_cast<double>(NUM_CATS) * std::max(1e-12, cdf_ap1[g + 1] - cdf_ap1[g]);
        sum += rates[g];
    }
    double scale = static_cast<double>(NUM_CATS) / sum;
    for (int g = 0; g < NUM_CATS; ++g) rates[g] *= scale;
}

// Symmetric Jacobi eigensolver for small N x N real symmetric matrices (N = 4 or 20)
// Computes A = V * diag(evals) * V^T, with V columns as orthonormal eigenvectors.
inline void jacobi_symmetric_eigen(int N, std::vector<double> A,
                                   std::vector<double>& evals,
                                   std::vector<double>& V) {
    V.assign(N * N, 0.0);
    for (int i = 0; i < N; ++i) V[i * N + i] = 1.0;

    for (int sweep = 0; sweep < 100; ++sweep) {
        double off_norm = 0.0;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                off_norm += A[p * N + q] * A[p * N + q];
            }
        }
        if (off_norm < 1e-30) break;

        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                double apq = A[p * N + q];
                if (std::fabs(apq) < 1e-18) continue;
                double app = A[p * N + p];
                double aqq = A[q * N + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                A[p * N + p] = app - t * apq;
                A[q * N + q] = aqq + t * apq;
                A[p * N + q] = 0.0;
                A[q * N + p] = 0.0;

                for (int r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * N + p];
                    double arq = A[r * N + q];
                    A[r * N + p] = A[p * N + r] = c * arp - s * arq;
                    A[r * N + q] = A[q * N + r] = s * arp + c * arq;
                }
                for (int r = 0; r < N; ++r) {
                    double vrp = V[r * N + p];
                    double vrq = V[r * N + q];
                    V[r * N + p] = c * vrp - s * vrq;
                    V[r * N + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(N);
    for (int i = 0; i < N; ++i) evals[i] = A[i * N + i];
}

struct SubstModel {
    Alphabet alphabet = Alphabet::DNA;
    int M = 4;              // 4 or 20
    int num_tip_states = 15;
    std::vector<uint32_t> state_mask;

    // Parameters
    std::vector<double> freqs;   // [M], sum = 1
    std::vector<double> exch;    // [M * M], symmetric exchangeabilities (diagonal 0)
    double alpha = 1.0;          // discrete Gamma shape
    double pinv = 0.0;           // proportion of invariant sites (0 = pure +G4)
    bool use_emp_freqs_aa = false;

    // Derived discrete Gamma rates and category weights
    std::array<double, NUM_CATS> cat_rates{};
    std::array<double, NUM_CATS> cat_weights{};

    // Eigendecomposition of Q: P(t) = U * exp(evals * t) * Uinv
    // AND spectral inner product: sum_i pi_i L_u(i) (P(t) L_v)_i = sum_k exp(evals[k]*t) * (Uinv*L_u)_k * (Uinv*L_v)_k
    std::vector<double> evals;   // [M], <= 0
    std::vector<double> U;       // [M * M], row-major U[i*M + k]
    std::vector<double> Uinv;    // [M * M], row-major Uinv[k*M + j]
    std::vector<double> UinvT;   // [M * M], transposed UinvT[j*M + k] = Uinv[k*M + j] for fast AVX2 projection!
    std::vector<double> tip_proj;// [num_tip_states * M], tip_proj[st*M + k] = sum_{j in mask[st]} Uinv[k*M + j]

    void init(const MSA& msa) {
        alphabet = msa.alphabet;
        M = msa.num_states;
        num_tip_states = msa.num_tip_states;
        state_mask = msa.state_mask;
        exch.assign(M * M, 0.0);
        freqs.resize(M);
        alpha = 1.0;
        pinv = 0.0;

        if (alphabet == Alphabet::DNA) {
            freqs = msa.emp_freqs;
            // Initialize GTR with HKY-like transition/transversion ratio 2.0 (better starting point than flat JC!)
            // Order: 0=A, 1=C, 2=G, 3=T; transitions: (0,2)=AG, (1,3)=CT
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    if (i != j) exch[i * 4 + j] = 1.0;
                }
            }
            exch[0 * 4 + 2] = exch[2 * 4 + 0] = 2.5;
            exch[1 * 4 + 3] = exch[3 * 4 + 1] = 2.5;
        } else {
            // LG+G4 default
            for (int i = 0; i < 20; ++i) freqs[i] = LG_FREQS[i];
            double fsum = 0.0;
            for (int i = 0; i < 20; ++i) fsum += freqs[i];
            for (int i = 0; i < 20; ++i) freqs[i] /= fsum;
            int idx = 0;
            for (int i = 1; i < 20; ++i) {
                for (int j = 0; j < i; ++j) {
                    exch[i * 20 + j] = exch[j * 20 + i] = LG_EXCH_LOWER[idx++];
                }
            }
        }
        update_rates();
        update_eigen();
    }

    void set_aa_freqs(bool use_emp, const std::vector<double>& emp) {
        use_emp_freqs_aa = use_emp;
        if (use_emp) {
            freqs = emp;
        } else {
            double s = 0.0;
            for (int i = 0; i < 20; ++i) { freqs[i] = LG_FREQS[i]; s += freqs[i]; }
            for (int i = 0; i < 20; ++i) freqs[i] /= s;
        }
        update_eigen();
    }

    // DNA GTR 6 rates: rAC, rAG, rAT, rCG, rCT, rGT (normalized so rGT == 1.0)
    void set_gtr_rates(const std::array<double, 5>& r) {
        exch.assign(16, 0.0);
        exch[0*4 + 1] = exch[1*4 + 0] = r[0]; // AC
        exch[0*4 + 2] = exch[2*4 + 0] = r[1]; // AG
        exch[0*4 + 3] = exch[3*4 + 0] = r[2]; // AT
        exch[1*4 + 2] = exch[2*4 + 1] = r[3]; // CG
        exch[1*4 + 3] = exch[3*4 + 1] = r[4]; // CT
        exch[2*4 + 3] = exch[3*4 + 2] = 1.0;  // GT
        update_eigen();
    }

    void set_gtr_rates6(const std::array<double, 6>& r) {
        double gt = std::max(r[5], 1e-12);
        exch.assign(16, 0.0);
        exch[0*4 + 1] = exch[1*4 + 0] = std::clamp(r[0] / gt, 1e-4, 1e4); // AC
        exch[0*4 + 2] = exch[2*4 + 0] = std::clamp(r[1] / gt, 1e-4, 1e4); // AG
        exch[0*4 + 3] = exch[3*4 + 0] = std::clamp(r[2] / gt, 1e-4, 1e4); // AT
        exch[1*4 + 2] = exch[2*4 + 1] = std::clamp(r[3] / gt, 1e-4, 1e4); // CG
        exch[1*4 + 3] = exch[3*4 + 1] = std::clamp(r[4] / gt, 1e-4, 1e4); // CT
        exch[2*4 + 3] = exch[3*4 + 2] = 1.0;                               // GT
        update_eigen();
    }

    std::array<double, 5> get_gtr_rates() const {
        double gt = std::max(exch[2*4 + 3], 1e-12);
        return {
            exch[0*4 + 1] / gt,
            exch[0*4 + 2] / gt,
            exch[0*4 + 3] / gt,
            exch[1*4 + 2] / gt,
            exch[1*4 + 3] / gt
        };
    }

    std::array<double, 6> get_gtr_rates6() const {
        auto r5 = get_gtr_rates();
        return {r5[0], r5[1], r5[2], r5[3], r5[4], 1.0};
    }

    void update_rates() {
        compute_gamma_rates(alpha, cat_rates);
        double w = (1.0 - pinv) / static_cast<double>(NUM_CATS);
        // Scale variable rates by 1/(1 - pinv) so mean rate over all sites remains 1.0!
        double rscale = 1.0 / std::max(1e-6, 1.0 - pinv);
        for (int g = 0; g < NUM_CATS; ++g) {
            cat_rates[g] *= rscale;
            cat_weights[g] = w;
        }
    }

    void update_eigen() {
        // Build Q = S * diag(freqs), normalize so -sum_i pi_i Q_ii = 1
        std::vector<double> Q(M * M, 0.0);
        double mu = 0.0;
        for (int i = 0; i < M; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < M; ++j) {
                if (i != j) {
                    Q[i * M + j] = exch[i * M + j] * freqs[j];
                    row_sum += Q[i * M + j];
                }
            }
            Q[i * M + i] = -row_sum;
            mu += freqs[i] * row_sum;
        }
        double inv_mu = (mu > 1e-30) ? (1.0 / mu) : 1.0;
        for (double& x : Q) x *= inv_mu;

        // Symmetrize: A = D * Q * D^{-1} where D = diag(sqrt(freqs))
        std::vector<double> sq(M), isq(M);
        for (int i = 0; i < M; ++i) {
            sq[i] = std::sqrt(std::max(freqs[i], 1e-12));
            isq[i] = 1.0 / sq[i];
        }
        std::vector<double> A(M * M, 0.0);
        for (int i = 0; i < M; ++i) {
            A[i * M + i] = Q[i * M + i];
            for (int j = i + 1; j < M; ++j) {
                double val = sq[i] * Q[i * M + j] * isq[j];
                A[i * M + j] = A[j * M + i] = val;
            }
        }

        std::vector<double> V;
        jacobi_symmetric_eigen(M, A, evals, V);

        // Clamp tiny positive numerical noise on the zero eigenvalue to 0.0
        for (int k = 0; k < M; ++k) {
            if (evals[k] > -1e-12) evals[k] = 0.0;
        }

        U.resize(M * M);
        Uinv.resize(M * M);
        UinvT.resize(M * M);
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < M; ++k) {
                U[i * M + k] = isq[i] * V[i * M + k];
                Uinv[k * M + i] = V[i * M + k] * sq[i];
                UinvT[i * M + k] = Uinv[k * M + i];
            }
        }

        // Precompute tip eigen-projections for all tip states (canonical + ambiguities + gap)
        tip_proj.assign(num_tip_states * M, 0.0);
        for (int st = 0; st < num_tip_states; ++st) {
            uint32_t mask = state_mask[st];
            for (int j = 0; j < M; ++j) {
                if (mask & (1u << j)) {
                    for (int k = 0; k < M; ++k) {
                        tip_proj[st * M + k] += Uinv[k * M + j];
                    }
                }
            }
        }
    }

    // Compute transition matrices for branch length t across all NUM_CATS categories.
    // P_col[cat * M * M + j * M + i] = P_{i, j}(cat_rates[cat] * t)  (transposed for AVX2 col-major matvec!)
    // P_tip[cat * num_tip_states * M + st * M + i] = sum_{j in mask[st]} P_{i, j}(cat_rates[cat] * t)
    template <typename Real>
    void compute_P(double t, Real* P_col, Real* P_tip = nullptr) const {
        double ex[20];
        for (int g = 0; g < NUM_CATS; ++g) {
            double rt = t * cat_rates[g];
            for (int k = 0; k < M; ++k) ex[k] = std::exp(evals[k] * rt);

            Real* Pg = P_col + g * M * M;
            for (int j = 0; j < M; ++j) {
                // Temporarily store e^{lambda_k rt} * Uinv[k, j]
                double tmp[20];
                for (int k = 0; k < M; ++k) tmp[k] = ex[k] * Uinv[k * M + j];
                Real* col = Pg + j * M;
                for (int i = 0; i < M; ++i) {
                    double s = 0.0;
                    const double* Ui = &U[i * M];
                    for (int k = 0; k < M; ++k) s += Ui[k] * tmp[k];
                    col[i] = static_cast<Real>(s > 0.0 ? s : 0.0);
                }
            }

            if (P_tip) {
                Real* Tg = P_tip + g * num_tip_states * M;
                // Canonical states 0..M-1 are directly the columns of Pg!
                for (int j = 0; j < M; ++j) {
                    std::copy(Pg + j * M, Pg + (j + 1) * M, Tg + j * M);
                }
                // Gap & ambiguity states M..num_tip_states-1
                for (int st = M; st < num_tip_states; ++st) {
                    Real* dst = Tg + st * M;
                    for (int i = 0; i < M; ++i) dst[i] = Real(0);
                    uint32_t mask = state_mask[st];
                    for (int j = 0; j < M; ++j) {
                        if (mask & (1u << j)) {
                            const Real* col = Pg + j * M;
                            for (int i = 0; i < M; ++i) dst[i] += col[i];
                        }
                    }
                }
            }
        }
    }
};

} // namespace sylvaml
