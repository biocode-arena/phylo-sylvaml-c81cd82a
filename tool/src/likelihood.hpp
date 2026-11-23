#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "model.hpp"
#include "msa.hpp"
#include "tree.hpp"

namespace sylvaml {

static constexpr double LN2 = 0.693147180559945309417232121458176568;

// Exact power-of-2 double: 2^{-d} for d >= 0 (returns 0.0 if d >= 1022)
inline double fast_neg_pow2_d(int32_t d) {
    if (d <= 0) return (d == 0) ? 1.0 : std::ldexp(1.0, -d);
    if (d >= 1022) return 0.0;
    uint64_t bits = static_cast<uint64_t>(1023 - d) << 52;
    return std::bit_cast<double>(bits);
}

// Rescale vector of M positive entries if max < threshold, by exact power of 2 (zero rounding error!)
template <typename Real>
inline void rescale_vec(Real* v, int M, int32_t& scale) {
    Real mx = Real(0);
    for (int i = 0; i < M; ++i) {
        if (v[i] > mx) mx = v[i];
    }
    if constexpr (std::is_same_v<Real, float>) {
        // 2^-20 = 9.536743164e-7f
        if (mx > 0.0f && mx < 9.536743164e-7f) {
            uint32_t bits = std::bit_cast<uint32_t>(mx);
            int exp2_val = static_cast<int>((bits >> 23) & 0xFF) - 127;
            int shift = -exp2_val;
            if (shift > 120) shift = 120;
            if (shift > 0) {
                float mult = std::bit_cast<float>(static_cast<uint32_t>(127 + shift) << 23);
                for (int i = 0; i < M; ++i) v[i] *= mult;
                scale += shift;
            }
        }
    } else {
        // 2^-100 ~= 7.8886e-31
        if (mx > 0.0 && mx < 7.888609052210118e-31) {
            uint64_t bits = std::bit_cast<uint64_t>(mx);
            int exp2_val = static_cast<int>((bits >> 52) & 0x7FF) - 1023;
            int shift = -exp2_val;
            if (shift > 900) shift = 900;
            if (shift > 0) {
                double mult = std::bit_cast<double>(static_cast<uint64_t>(1023 + shift) << 52);
                for (int i = 0; i < M; ++i) v[i] *= mult;
                scale += shift;
            }
        }
    }
}

#ifdef __AVX2__
inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

// Fused dual-matvec + Hadamard multiply + fast max for Protein float (M=20):
// Computes out[i] = (Pa * ap)[i] * (Pb * bp)[i], rescales if needed!
// 6 independent FMA chains saturate Zen-3's dual 256-bit FMA pipes cleanly!
inline void matvec_mul_20f(const float* Pa, const float* ap,
                           const float* Pb, const float* bp,
                           float* out, int32_t& scale) {
    __m256 va0 = _mm256_broadcast_ss(ap + 0);
    __m128 va0_4 = _mm256_castps256_ps128(va0);
    __m256 a0 = _mm256_mul_ps(va0, _mm256_loadu_ps(Pa + 0));
    __m256 a1 = _mm256_mul_ps(va0, _mm256_loadu_ps(Pa + 8));
    __m128 a2 = _mm_mul_ps(va0_4, _mm_loadu_ps(Pa + 16));

    __m256 vb0 = _mm256_broadcast_ss(bp + 0);
    __m128 vb0_4 = _mm256_castps256_ps128(vb0);
    __m256 b0 = _mm256_mul_ps(vb0, _mm256_loadu_ps(Pb + 0));
    __m256 b1 = _mm256_mul_ps(vb0, _mm256_loadu_ps(Pb + 8));
    __m128 b2 = _mm_mul_ps(vb0_4, _mm_loadu_ps(Pb + 16));

    for (int j = 1; j < 20; ++j) {
        const float* Paj = Pa + j * 20;
        const float* Pbj = Pb + j * 20;
        __m256 vaj = _mm256_broadcast_ss(ap + j);
        __m128 vaj4 = _mm256_castps256_ps128(vaj);
        __m256 vbj = _mm256_broadcast_ss(bp + j);
        __m128 vbj4 = _mm256_castps256_ps128(vbj);
        a0 = _mm256_fmadd_ps(vaj, _mm256_loadu_ps(Paj + 0), a0);
        b0 = _mm256_fmadd_ps(vbj, _mm256_loadu_ps(Pbj + 0), b0);
        a1 = _mm256_fmadd_ps(vaj, _mm256_loadu_ps(Paj + 8), a1);
        b1 = _mm256_fmadd_ps(vbj, _mm256_loadu_ps(Pbj + 8), b1);
        a2 = _mm_fmadd_ps(vaj4, _mm_loadu_ps(Paj + 16), a2);
        b2 = _mm_fmadd_ps(vbj4, _mm_loadu_ps(Pbj + 16), b2);
    }

    __m256 r0 = _mm256_mul_ps(a0, b0);
    __m256 r1 = _mm256_mul_ps(a1, b1);
    __m128 r2 = _mm_mul_ps(a2, b2);

    // Fast SIMD max check for rescaling
    __m256 m8 = _mm256_max_ps(r0, r1);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    m4 = _mm_max_ps(m4, r2);
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float mx = _mm_cvtss_f32(m4);

    if (mx > 0.0f && mx < 9.536743164e-7f) {
        uint32_t bits = std::bit_cast<uint32_t>(mx);
        int exp2_val = static_cast<int>((bits >> 23) & 0xFF) - 127;
        int shift = -exp2_val;
        if (shift > 120) shift = 120;
        if (shift > 0) {
            float mult = std::bit_cast<float>(static_cast<uint32_t>(127 + shift) << 23);
            __m256 vm = _mm256_set1_ps(mult);
            __m128 vm4 = _mm_set1_ps(mult);
            r0 = _mm256_mul_ps(r0, vm);
            r1 = _mm256_mul_ps(r1, vm);
            r2 = _mm_mul_ps(r2, vm4);
            scale += shift;
        }
    }
    _mm256_storeu_ps(out + 0, r0);
    _mm256_storeu_ps(out + 8, r1);
    _mm_storeu_ps(out + 16, r2);
}
#endif

// Column-major transition matrix-vector multiply: out[i] = sum_j P_col[j*M + i] * L[j]
template <typename Real>
inline void matvec_col_M(const Real* P_col, const Real* L, Real* out, int M) {
    if (M == 4) {
#ifdef __AVX2__
        if constexpr (std::is_same_v<Real, double>) {
            __m256d acc0 = _mm256_mul_pd(_mm256_broadcast_sd(L + 0), _mm256_loadu_pd(P_col + 0));
            __m256d acc1 = _mm256_mul_pd(_mm256_broadcast_sd(L + 1), _mm256_loadu_pd(P_col + 4));
            acc0 = _mm256_fmadd_pd(_mm256_broadcast_sd(L + 2), _mm256_loadu_pd(P_col + 8), acc0);
            acc1 = _mm256_fmadd_pd(_mm256_broadcast_sd(L + 3), _mm256_loadu_pd(P_col + 12), acc1);
            _mm256_storeu_pd(out, _mm256_add_pd(acc0, acc1));
            return;
        } else {
            __m128 acc0 = _mm_mul_ps(_mm_broadcast_ss(L + 0), _mm_loadu_ps(P_col + 0));
            __m128 acc1 = _mm_mul_ps(_mm_broadcast_ss(L + 1), _mm_loadu_ps(P_col + 4));
            acc0 = _mm_fmadd_ps(_mm_broadcast_ss(L + 2), _mm_loadu_ps(P_col + 8), acc0);
            acc1 = _mm_fmadd_ps(_mm_broadcast_ss(L + 3), _mm_loadu_ps(P_col + 12), acc1);
            _mm_storeu_ps(out, _mm_add_ps(acc0, acc1));
            return;
        }
#endif
        Real l0 = L[0], l1 = L[1], l2 = L[2], l3 = L[3];
        for (int i = 0; i < 4; ++i) {
            out[i] = P_col[i] * l0 + P_col[4 + i] * l1 + P_col[8 + i] * l2 + P_col[12 + i] * l3;
        }
        return;
    }

    // Protein M = 20: unroll j by 2 with dual accumulator chains to saturate Zen-3 FMA pipes!
#ifdef __AVX2__
    if constexpr (std::is_same_v<Real, float>) {
        __m256 v0 = _mm256_broadcast_ss(L + 0);
        __m128 v0_4 = _mm256_castps256_ps128(v0);
        __m256 a0 = _mm256_mul_ps(v0, _mm256_loadu_ps(P_col + 0));
        __m256 a1 = _mm256_mul_ps(v0, _mm256_loadu_ps(P_col + 8));
        __m128 a2 = _mm_mul_ps(v0_4, _mm_loadu_ps(P_col + 16));

        __m256 v1 = _mm256_broadcast_ss(L + 1);
        __m128 v1_4 = _mm256_castps256_ps128(v1);
        __m256 b0 = _mm256_mul_ps(v1, _mm256_loadu_ps(P_col + 20));
        __m256 b1 = _mm256_mul_ps(v1, _mm256_loadu_ps(P_col + 28));
        __m128 b2 = _mm_mul_ps(v1_4, _mm_loadu_ps(P_col + 36));

        for (int j = 2; j < 20; j += 2) {
            const float* Pj0 = P_col + j * 20;
            const float* Pj1 = Pj0 + 20;
            __m256 vj0 = _mm256_broadcast_ss(L + j);
            __m128 vj0_4 = _mm256_castps256_ps128(vj0);
            __m256 vj1 = _mm256_broadcast_ss(L + j + 1);
            __m128 vj1_4 = _mm256_castps256_ps128(vj1);
            a0 = _mm256_fmadd_ps(vj0, _mm256_loadu_ps(Pj0 + 0), a0);
            b0 = _mm256_fmadd_ps(vj1, _mm256_loadu_ps(Pj1 + 0), b0);
            a1 = _mm256_fmadd_ps(vj0, _mm256_loadu_ps(Pj0 + 8), a1);
            b1 = _mm256_fmadd_ps(vj1, _mm256_loadu_ps(Pj1 + 8), b1);
            a2 = _mm_fmadd_ps(vj0_4, _mm_loadu_ps(Pj0 + 16), a2);
            b2 = _mm_fmadd_ps(vj1_4, _mm_loadu_ps(Pj1 + 16), b2);
        }
        _mm256_storeu_ps(out + 0, _mm256_add_ps(a0, b0));
        _mm256_storeu_ps(out + 8, _mm256_add_ps(a1, b1));
        _mm_storeu_ps(out + 16, _mm_add_ps(a2, b2));
        return;
    } else {
        __m256d v0 = _mm256_broadcast_sd(L + 0);
        __m256d a0 = _mm256_mul_pd(v0, _mm256_loadu_pd(P_col + 0));
        __m256d a1 = _mm256_mul_pd(v0, _mm256_loadu_pd(P_col + 4));
        __m256d a2 = _mm256_mul_pd(v0, _mm256_loadu_pd(P_col + 8));
        __m256d a3 = _mm256_mul_pd(v0, _mm256_loadu_pd(P_col + 12));
        __m256d a4 = _mm256_mul_pd(v0, _mm256_loadu_pd(P_col + 16));
        for (int j = 1; j < 20; ++j) {
            const double* Pj = P_col + j * 20;
            __m256d vj = _mm256_broadcast_sd(L + j);
            a0 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Pj + 0), a0);
            a1 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Pj + 4), a1);
            a2 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Pj + 8), a2);
            a3 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Pj + 12), a3);
            a4 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Pj + 16), a4);
        }
        _mm256_storeu_pd(out + 0, a0);
        _mm256_storeu_pd(out + 4, a1);
        _mm256_storeu_pd(out + 8, a2);
        _mm256_storeu_pd(out + 12, a3);
        _mm256_storeu_pd(out + 16, a4);
        return;
    }
#endif
    for (int i = 0; i < M; ++i) out[i] = P_col[i] * L[0];
    for (int j = 1; j < M; ++j) {
        const Real* Pj = P_col + j * M;
        Real lj = L[j];
        for (int i = 0; i < M; ++i) out[i] += Pj[i] * lj;
    }
}

// Project CLV vector L (Real) to eigenbasis (double): out[k] = sum_j UinvT[j*M + k] * L[j]
template <typename Real>
inline void project_eigen_M(const double* UinvT, const Real* L, double* out, int M) {
    if (M == 4) {
#ifdef __AVX2__
        double l0 = static_cast<double>(L[0]);
        double l1 = static_cast<double>(L[1]);
        double l2 = static_cast<double>(L[2]);
        double l3 = static_cast<double>(L[3]);
        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(l0), _mm256_loadu_pd(UinvT + 0));
        acc = _mm256_fmadd_pd(_mm256_set1_pd(l1), _mm256_loadu_pd(UinvT + 4), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(l2), _mm256_loadu_pd(UinvT + 8), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(l3), _mm256_loadu_pd(UinvT + 12), acc);
        _mm256_storeu_pd(out, acc);
#else
        double l0 = L[0], l1 = L[1], l2 = L[2], l3 = L[3];
        for (int k = 0; k < 4; ++k) {
            out[k] = UinvT[k]*l0 + UinvT[4+k]*l1 + UinvT[8+k]*l2 + UinvT[12+k]*l3;
        }
#endif
        return;
    }

#ifdef __AVX2__
    __m256d v0 = _mm256_set1_pd(static_cast<double>(L[0]));
    __m256d a0 = _mm256_mul_pd(v0, _mm256_loadu_pd(UinvT + 0));
    __m256d a1 = _mm256_mul_pd(v0, _mm256_loadu_pd(UinvT + 4));
    __m256d a2 = _mm256_mul_pd(v0, _mm256_loadu_pd(UinvT + 8));
    __m256d a3 = _mm256_mul_pd(v0, _mm256_loadu_pd(UinvT + 12));
    __m256d a4 = _mm256_mul_pd(v0, _mm256_loadu_pd(UinvT + 16));
    for (int j = 1; j < 20; ++j) {
        const double* Rj = UinvT + j * 20;
        __m256d vj = _mm256_set1_pd(static_cast<double>(L[j]));
        a0 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Rj + 0), a0);
        a1 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Rj + 4), a1);
        a2 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Rj + 8), a2);
        a3 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Rj + 12), a3);
        a4 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(Rj + 16), a4);
    }
    _mm256_storeu_pd(out + 0, a0);
    _mm256_storeu_pd(out + 4, a1);
    _mm256_storeu_pd(out + 8, a2);
    _mm256_storeu_pd(out + 12, a3);
    _mm256_storeu_pd(out + 16, a4);
    return;
#endif
    for (int k = 0; k < M; ++k) out[k] = UinvT[k] * static_cast<double>(L[0]);
    for (int j = 1; j < M; ++j) {
        const double* Rj = UinvT + j * M;
        double lj = static_cast<double>(L[j]);
        for (int k = 0; k < M; ++k) out[k] += Rj[k] * lj;
    }
}

template <typename Real>
struct CLVBuffer {
    std::vector<Real> vals;     // [P * NUM_CATS * M]
    std::vector<int32_t> scale; // [P * NUM_CATS]
    std::vector<uint64_t> gap;  // [num_words]

    void allocate(int P, int M, int W) {
        vals.resize(static_cast<size_t>(P) * NUM_CATS * M);
        scale.assign(static_cast<size_t>(P) * NUM_CATS, 0);
        gap.assign(W, 0ULL);
    }

    void copy_from(const CLVBuffer<Real>& other) {
        vals = other.vals;
        scale = other.scale;
        gap = other.gap;
    }
};

// Lightweight view pointing either to a tip sequence or an internal CLVBuffer
template <typename Real>
struct SideView {
    bool is_tip = false;
    const uint8_t* tip_states = nullptr;
    const uint64_t* gap_mask = nullptr;
    const Real* vals = nullptr;
    const int32_t* scale = nullptr;
};

// Precomputed spectral edge data for ultra-fast Newton-Raphson branch length optimization
struct EdgeSpectral {
    int n_active = 0;
    double const_ll = 0.0;
    std::vector<int> active_pat;       // [n_active]
    std::vector<double> C;             // [n_active * NUM_CATS * M]
    std::vector<int32_t> scale_sum;    // [n_active * NUM_CATS]
};

// Pre-projected eigenbasis buffer for a pruned subtree X (reused across all candidate SPR regraft edges!)
struct PreProjectedCLV {
    bool is_tip = false;
    const uint8_t* tip_states = nullptr;
    const uint64_t* gap_mask = nullptr;
    const int32_t* scale = nullptr;
    std::vector<double> proj; // [P * NUM_CATS * M] if !is_tip
};

template <typename Real>
struct LikelihoodEngine {
    const MSA& msa;
    SubstModel& model;
    int N;       // active unique taxa
    int P;       // num_patterns
    int M;       // num_states (4 or 20)
    int W;       // num_words = (P+63)/64
    int threads;
    bool full_3view;   // true: 3*(N-2) CLVs (fast move-level parallel); false: N-2 CLVs (compact RAM + site-level parallel)
    bool use_site_omp; // true when per-CLV work is large enough for OpenMP site-block parallelism

    // CLV pool
    std::vector<CLVBuffer<Real>> pool;
    // Mode B (full_3view): valid[(node - N)*3 + slot]
    std::vector<uint8_t> valid_3v;
    // Mode A (compact): orient[node - N] in {0, 1, 2, -1}
    std::vector<int8_t> orient_c;
    bool fresh_invalid = true;

    // Reusable scratch buffer for single-threaded calls
    EdgeSpectral shared_sp;

    LikelihoodEngine(const MSA& m, SubstModel& mod, int n_threads, bool force_compact = false)
        : msa(m), model(mod), N(m.n_taxa), P(m.num_patterns), M(m.num_states), W(m.num_words),
          threads(std::max(1, n_threads)) {
        size_t clv_bytes = static_cast<size_t>(P) * NUM_CATS * (M * sizeof(Real) + sizeof(int32_t)) +
                           static_cast<size_t>(W) * sizeof(uint64_t);
        size_t n_int = (N >= 3) ? static_cast<size_t>(N - 2) : 1;
        size_t bytes_3v = 3 * n_int * clv_bytes;

        // Use full 3-view mode if it fits comfortably under 12 GiB!
        full_3view = (!force_compact) && (bytes_3v <= (12ULL << 30));
        // When full_3view && N >= 32, node/edge/subtree-level parallelism across threads avoids inner OpenMP
        // barrier overhead and keeps L1/L2 caches private! Use site-level OpenMP in compact Mode A or tiny N.
        use_site_omp = (threads > 1) && (!full_3view || N < 32) && (static_cast<size_t>(P) * M >= 4096);

        if (full_3view) {
            pool.resize(3 * n_int);
            for (auto& buf : pool) buf.allocate(P, M, W);
            valid_3v.assign(3 * n_int, 0);
        } else {
            pool.resize(n_int);
            for (auto& buf : pool) buf.allocate(P, M, W);
            orient_c.assign(n_int, -1);
        }
        fresh_invalid = true;
    }

    inline CLVBuffer<Real>& clv_3v(int node, int slot) {
        return pool[static_cast<size_t>(node - N) * 3 + slot];
    }
    inline const CLVBuffer<Real>& clv_3v(int node, int slot) const {
        return pool[static_cast<size_t>(node - N) * 3 + slot];
    }
    inline CLVBuffer<Real>& clv_c(int node) {
        return pool[static_cast<size_t>(node - N)];
    }
    inline const CLVBuffer<Real>& clv_c(int node) const {
        return pool[static_cast<size_t>(node - N)];
    }

    inline SideView<Real> view_tip(int tip) const {
        SideView<Real> sv;
        sv.is_tip = true;
        sv.tip_states = msa.tip_states.data() + static_cast<size_t>(tip) * P;
        sv.gap_mask = msa.tip_gap.data() + static_cast<size_t>(tip) * W;
        return sv;
    }

    inline SideView<Real> view_clv(const CLVBuffer<Real>& buf) const {
        SideView<Real> sv;
        sv.is_tip = false;
        sv.gap_mask = buf.gap.data();
        sv.vals = buf.vals.data();
        sv.scale = buf.scale.data();
        return sv;
    }

    inline SideView<Real> view_node(int node, int slot) const {
        if (node < N) return view_tip(node);
        if (full_3view) return view_clv(clv_3v(node, slot));
        return view_clv(clv_c(node));
    }

    void invalidate_all() {
        if (full_3view) std::fill(valid_3v.begin(), valid_3v.end(), 0);
        else std::fill(orient_c.begin(), orient_c.end(), -1);
        fresh_invalid = true;
    }

    // Find an internal node centroid of the tree (O(N), iterative) to minimize parallel postorder/preorder depth!
    static int find_centroid(const Tree& tree) {
        int N = tree.n_taxa;
        if (N < 3) return 0;
        int start = N;
        std::vector<int> parent(tree.n_nodes, -1);
        std::vector<int> order;
        order.reserve(tree.n_nodes);
        parent[start] = start;
        order.push_back(start);
        for (size_t i = 0; i < order.size(); ++i) {
            int u = order[i];
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (parent[v] == -1) {
                    parent[v] = u;
                    order.push_back(v);
                }
            }
        }
        std::vector<int> sub(tree.n_nodes, 1);
        int best_node = start;
        int best_max_comp = tree.n_nodes;
        for (int idx = static_cast<int>(order.size()) - 1; idx >= 0; --idx) {
            int u = order[idx];
            int max_c = 0;
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (v != parent[u]) {
                    sub[u] += sub[v];
                    if (sub[v] > max_c) max_c = sub[v];
                }
            }
            int up = tree.n_nodes - sub[u];
            if (up > max_c) max_c = up;
            if (!tree.is_tip(u) && max_c < best_max_comp) {
                best_max_comp = max_c;
                best_node = u;
            }
        }
        return best_node;
    }

    // Mode A O(radius) path-only invalidation BEFORE calling tree.apply_spr(e_prune, p, target_edge, ...).
    // Assumes orient_c currently points toward e_prune (established by ensure_clv on e_prune endpoints).
    void invalidate_spr_path_compact(const Tree& tree, int p, int target_edge) {
        if (full_3view) return;
        int tu = tree.edges[target_edge].u;
        int tv = tree.edges[target_edge].v;
        auto mark_walk = [&](int cur) -> bool {
            int steps = 0;
            while (cur != p && steps <= tree.n_nodes) {
                if (tree.is_tip(cur)) return true;
                int8_t o = orient_c[cur - N];
                if (o < 0) return false;
                int nxt = tree.nbr[cur][o];
                orient_c[cur - N] = -1;
                cur = nxt;
                ++steps;
            }
            return (cur == p);
        };
        bool ok1 = tree.is_tip(tu) ? true : mark_walk(tu);
        bool ok2 = tree.is_tip(tv) ? true : mark_walk(tv);
        if (!tree.is_tip(p)) orient_c[p - N] = -1;
        if (!ok1 || !ok2) {
            invalidate_all();
        }
    }

    // Core Felsenstein pruning combination: dst = (P(ta) * A) * (P(tb) * B)
    void combine_views(const SideView<Real>& A, double ta,
                       const SideView<Real>& B, double tb,
                       CLVBuffer<Real>& dst, bool allow_omp = true) const {
        // Precompute transition matrices
        Real Pa_col[NUM_CATS * 400];
        Real Pa_tip[NUM_CATS * 24 * 20];
        Real Pb_col[NUM_CATS * 400];
        Real Pb_tip[NUM_CATS * 24 * 20];

        model.compute_P<Real>(ta, Pa_col, A.is_tip ? Pa_tip : nullptr);
        model.compute_P<Real>(tb, Pb_col, B.is_tip ? Pb_tip : nullptr);

        const int nt = model.num_tip_states;
        const int M_loc = M;
        const int P_loc = P;
        const int W_loc = W;
        const bool par = allow_omp && use_site_omp;

        const uint64_t* ga_ptr = A.gap_mask;
        const uint64_t* gb_ptr = B.gap_mask;
        uint64_t* gd_ptr = dst.gap.data();
        Real* dst_vals = dst.vals.data();
        int32_t* dst_scale = dst.scale.data();

        if (A.is_tip && B.is_tip) {
            const uint8_t* sa = A.tip_states;
            const uint8_t* sb = B.tip_states;
            #pragma omp parallel for schedule(static) if(par) num_threads(threads)
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = ga_ptr[w];
                uint64_t gb = gb_ptr[w];
                uint64_t both = ga & gb;
                gd_ptr[w] = both;
                if (both == ~0ULL) continue; // All 64 sites are gaps on both sides!

                int p_start = w << 6;
                int p_end = std::min(p_start + 64, P_loc);
                for (int p = p_start; p < p_end; ++p) {
                    uint64_t bit = 1ULL << (p & 63);
                    if (both & bit) continue;
                    Real* out_p = dst_vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    int32_t* sc_p = dst_scale + static_cast<size_t>(p) * NUM_CATS;
                    if (ga & bit) {
                        uint8_t stb = sb[p];
                        for (int g = 0; g < NUM_CATS; ++g) {
                            const Real* pb = Pb_tip + (g * nt + stb) * M_loc;
                            std::memcpy(out_p + g * M_loc, pb, M_loc * sizeof(Real));
                            sc_p[g] = 0;
                        }
                    } else if (gb & bit) {
                        uint8_t sta = sa[p];
                        for (int g = 0; g < NUM_CATS; ++g) {
                            const Real* pa = Pa_tip + (g * nt + sta) * M_loc;
                            std::memcpy(out_p + g * M_loc, pa, M_loc * sizeof(Real));
                            sc_p[g] = 0;
                        }
                    } else {
                        uint8_t sta = sa[p];
                        uint8_t stb = sb[p];
                        for (int g = 0; g < NUM_CATS; ++g) {
                            const Real* pa = Pa_tip + (g * nt + sta) * M_loc;
                            const Real* pb = Pb_tip + (g * nt + stb) * M_loc;
                            Real* og = out_p + g * M_loc;
                            for (int i = 0; i < M_loc; ++i) og[i] = pa[i] * pb[i];
                            int32_t sc = 0;
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    }
                }
            }
        } else if (A.is_tip != B.is_tip) {
            // Normalize so tip is T and internal is I
            const SideView<Real>& T = A.is_tip ? A : B;
            const SideView<Real>& I = A.is_tip ? B : A;
            const Real* Pt_tip = A.is_tip ? Pa_tip : Pb_tip;
            const Real* Pi_col = A.is_tip ? Pb_col : Pa_col;
            const uint8_t* st_tip = T.tip_states;
            const uint64_t* gt_ptr = T.gap_mask;
            const uint64_t* gi_ptr = I.gap_mask;
            const Real* ivals = I.vals;
            const int32_t* iscale = I.scale;

            #pragma omp parallel for schedule(static) if(par) num_threads(threads)
            for (int w = 0; w < W_loc; ++w) {
                uint64_t gt = gt_ptr[w];
                uint64_t gi = gi_ptr[w];
                uint64_t both = gt & gi;
                gd_ptr[w] = both;
                if (both == ~0ULL) continue;

                int p_start = w << 6;
                int p_end = std::min(p_start + 64, P_loc);
                for (int p = p_start; p < p_end; ++p) {
                    uint64_t bit = 1ULL << (p & 63);
                    if (both & bit) continue;
                    Real* out_p = dst_vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    int32_t* sc_p = dst_scale + static_cast<size_t>(p) * NUM_CATS;
                    if (gi & bit) {
                        uint8_t st = st_tip[p];
                        for (int g = 0; g < NUM_CATS; ++g) {
                            const Real* pt = Pt_tip + (g * nt + st) * M_loc;
                            std::memcpy(out_p + g * M_loc, pt, M_loc * sizeof(Real));
                            sc_p[g] = 0;
                        }
                    } else if (gt & bit) {
                        const Real* in_p = ivals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* isc_p = iscale + static_cast<size_t>(p) * NUM_CATS;
                        for (int g = 0; g < NUM_CATS; ++g) {
                            Real* og = out_p + g * M_loc;
                            matvec_col_M(Pi_col + g * M_loc * M_loc, in_p + g * M_loc, og, M_loc);
                            int32_t sc = isc_p[g];
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    } else {
                        uint8_t st = st_tip[p];
                        const Real* in_p = ivals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* isc_p = iscale + static_cast<size_t>(p) * NUM_CATS;
                        for (int g = 0; g < NUM_CATS; ++g) {
                            Real* og = out_p + g * M_loc;
                            matvec_col_M(Pi_col + g * M_loc * M_loc, in_p + g * M_loc, og, M_loc);
                            const Real* pt = Pt_tip + (g * nt + st) * M_loc;
                            for (int i = 0; i < M_loc; ++i) og[i] *= pt[i];
                            int32_t sc = isc_p[g];
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    }
                }
            }
        } else {
            // Both internal
            const Real* avals = A.vals;
            const int32_t* ascale = A.scale;
            const Real* bvals = B.vals;
            const int32_t* bscale = B.scale;

            #pragma omp parallel for schedule(static) if(par) num_threads(threads)
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = ga_ptr[w];
                uint64_t gb = gb_ptr[w];
                uint64_t both = ga & gb;
                gd_ptr[w] = both;
                if (both == ~0ULL) continue;

                int p_start = w << 6;
                int p_end = std::min(p_start + 64, P_loc);
                Real tmp[20];
                for (int p = p_start; p < p_end; ++p) {
                    uint64_t bit = 1ULL << (p & 63);
                    if (both & bit) continue;
                    Real* out_p = dst_vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    int32_t* sc_p = dst_scale + static_cast<size_t>(p) * NUM_CATS;
                    if (ga & bit) {
                        const Real* bp = bvals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* bsc = bscale + static_cast<size_t>(p) * NUM_CATS;
                        for (int g = 0; g < NUM_CATS; ++g) {
                            Real* og = out_p + g * M_loc;
                            matvec_col_M(Pb_col + g * M_loc * M_loc, bp + g * M_loc, og, M_loc);
                            int32_t sc = bsc[g];
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    } else if (gb & bit) {
                        const Real* ap = avals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* asc = ascale + static_cast<size_t>(p) * NUM_CATS;
                        for (int g = 0; g < NUM_CATS; ++g) {
                            Real* og = out_p + g * M_loc;
                            matvec_col_M(Pa_col + g * M_loc * M_loc, ap + g * M_loc, og, M_loc);
                            int32_t sc = asc[g];
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    } else {
                        const Real* ap = avals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* asc = ascale + static_cast<size_t>(p) * NUM_CATS;
                        const Real* bp = bvals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                        const int32_t* bsc = bscale + static_cast<size_t>(p) * NUM_CATS;
                        for (int g = 0; g < NUM_CATS; ++g) {
                            Real* og = out_p + g * M_loc;
                            int32_t sc = asc[g] + bsc[g];
#ifdef __AVX2__
                            if constexpr (std::is_same_v<Real, float>) {
                                if (M_loc == 20) {
                                    matvec_mul_20f(Pa_col + g * 400, ap + g * 20,
                                                   Pb_col + g * 400, bp + g * 20, og, sc);
                                    sc_p[g] = sc;
                                    continue;
                                }
                            }
#endif
                            matvec_col_M(Pa_col + g * M_loc * M_loc, ap + g * M_loc, og, M_loc);
                            matvec_col_M(Pb_col + g * M_loc * M_loc, bp + g * M_loc, tmp, M_loc);
                            for (int i = 0; i < M_loc; ++i) og[i] *= tmp[i];
                            rescale_vec(og, M_loc, sc);
                            sc_p[g] = sc;
                        }
                    }
                }
            }
        }
    }

    // Ensure directed CLV at (node, slot) is up to date (works seamlessly in BOTH Mode A and Mode B!)
    // Completely iterative (stack-safe for 10,000-taxon caterpillars).
    void ensure_clv(const Tree& tree, int node, int slot, bool allow_omp = true) {
        if (tree.is_tip(node)) return;
        if (full_3view) {
            if (valid_3v[static_cast<size_t>(node - N) * 3 + slot]) return;
        } else {
            if (orient_c[node - N] == slot) return;
        }

        // Iterative postorder traversal of invalid dependencies
        struct Task { int u; int s0; uint8_t expanded; };
        std::vector<Task> st;
        st.push_back({node, slot, 0});
        while (!st.empty()) {
            Task t = st.back();
            st.pop_back();
            if (tree.is_tip(t.u)) continue;
            if (full_3view) {
                if (valid_3v[static_cast<size_t>(t.u - N) * 3 + t.s0]) continue;
            } else {
                if (orient_c[t.u - N] == t.s0) continue;
            }

            int s1, s2;
            Tree::other_slots(t.s0, s1, s2);
            int c1 = tree.nbr[t.u][s1], r1 = tree.rslot[t.u][s1];
            int c2 = tree.nbr[t.u][s2], r2 = tree.rslot[t.u][s2];

            if (!t.expanded) {
                st.push_back({t.u, t.s0, 1});
                if (!tree.is_tip(c2)) {
                    bool ok2 = full_3view ? (valid_3v[static_cast<size_t>(c2 - N) * 3 + r2] != 0)
                                          : (orient_c[c2 - N] == r2);
                    if (!ok2) st.push_back({c2, r2, 0});
                }
                if (!tree.is_tip(c1)) {
                    bool ok1 = full_3view ? (valid_3v[static_cast<size_t>(c1 - N) * 3 + r1] != 0)
                                          : (orient_c[c1 - N] == r1);
                    if (!ok1) st.push_back({c1, r1, 0});
                }
            } else {
                double l1 = tree.edges[tree.eid[t.u][s1]].len;
                double l2 = tree.edges[tree.eid[t.u][s2]].len;
                CLVBuffer<Real>& dst = full_3view ? clv_3v(t.u, t.s0) : clv_c(t.u);
                combine_views(view_node(c1, r1), l1, view_node(c2, r2), l2, dst, allow_omp);
                if (full_3view) valid_3v[static_cast<size_t>(t.u - N) * 3 + t.s0] = 1;
                else orient_c[t.u - N] = static_cast<int8_t>(t.s0);
            }
        }
        fresh_invalid = false;
    }

    // Refresh ALL 3*(N-2) directed CLVs in Mode B (postorder + preorder), or orient to edge 0 in Mode A
    void refresh_all(const Tree& tree) {
        if (N < 3) return;
        invalidate_all();
        if (!full_3view) {
            int e0 = 0;
            ensure_clv(tree, tree.edges[e0].u, tree.edges[e0].su);
            ensure_clv(tree, tree.edges[e0].v, tree.edges[e0].sv);
            return;
        }
        int root = find_centroid(tree);
        std::vector<int> parent(tree.n_nodes, -1), pslot(tree.n_nodes, -1);
        std::vector<int> order;
        order.reserve(tree.n_nodes);
        parent[root] = root;
        order.push_back(root);
        for (size_t i = 0; i < order.size(); ++i) {
            int u = order[i];
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (parent[v] == -1) {
                    parent[v] = u;
                    pslot[v] = tree.rslot[u][s];
                    order.push_back(v);
                }
            }
        }

        // Postorder (levels can even be parallelized across nodes when !use_site_omp!)
        if (!use_site_omp && threads > 1 && N >= 64) {
            // Level-by-level parallel postorder & preorder!
            std::vector<int> depth(tree.n_nodes, 0);
            int max_d = 0;
            for (size_t i = 1; i < order.size(); ++i) {
                int u = order[i];
                depth[u] = depth[parent[u]] + 1;
                if (depth[u] > max_d) max_d = depth[u];
            }
            std::vector<std::vector<int>> levels(max_d + 1);
            for (int u : order) {
                if (!tree.is_tip(u)) levels[depth[u]].push_back(u);
            }
            // Postorder bottom-up
            for (int d = max_d; d >= 1; --d) {
                const auto& lv = levels[d];
                #pragma omp parallel for schedule(static) if(lv.size() >= 8) num_threads(threads)
                for (size_t idx = 0; idx < lv.size(); ++idx) {
                    int u = lv[idx];
                    int s0 = pslot[u], s1, s2;
                    Tree::other_slots(s0, s1, s2);
                    combine_views(view_node(tree.nbr[u][s1], tree.rslot[u][s1]),
                                  tree.edges[tree.eid[u][s1]].len,
                                  view_node(tree.nbr[u][s2], tree.rslot[u][s2]),
                                  tree.edges[tree.eid[u][s2]].len,
                                  clv_3v(u, s0), false);
                    valid_3v[static_cast<size_t>(u - N) * 3 + s0] = 1;
                }
            }
            // Root all 3 slots
            for (int s0 = 0; s0 < 3; ++s0) {
                int s1, s2;
                Tree::other_slots(s0, s1, s2);
                combine_views(view_node(tree.nbr[root][s1], tree.rslot[root][s1]),
                              tree.edges[tree.eid[root][s1]].len,
                              view_node(tree.nbr[root][s2], tree.rslot[root][s2]),
                              tree.edges[tree.eid[root][s2]].len,
                              clv_3v(root, s0), false);
                valid_3v[static_cast<size_t>(root - N) * 3 + s0] = 1;
            }
            // Preorder top-down
            for (int d = 1; d <= max_d; ++d) {
                const auto& lv = levels[d];
                #pragma omp parallel for schedule(static) if(lv.size() >= 8) num_threads(threads)
                for (size_t idx = 0; idx < lv.size(); ++idx) {
                    int u = lv[idx];
                    int s0 = pslot[u], s1, s2;
                    Tree::other_slots(s0, s1, s2);
                    auto vp = view_node(tree.nbr[u][s0], tree.rslot[u][s0]);
                    double lp = tree.edges[tree.eid[u][s0]].len;
                    auto v1 = view_node(tree.nbr[u][s1], tree.rslot[u][s1]);
                    double l1 = tree.edges[tree.eid[u][s1]].len;
                    auto v2 = view_node(tree.nbr[u][s2], tree.rslot[u][s2]);
                    double l2 = tree.edges[tree.eid[u][s2]].len;
                    combine_views(vp, lp, v2, l2, clv_3v(u, s1), false);
                    valid_3v[static_cast<size_t>(u - N) * 3 + s1] = 1;
                    combine_views(vp, lp, v1, l1, clv_3v(u, s2), false);
                    valid_3v[static_cast<size_t>(u - N) * 3 + s2] = 1;
                }
            }
        } else {
            for (int idx = static_cast<int>(order.size()) - 1; idx >= 1; --idx) {
                int u = order[idx];
                if (tree.is_tip(u)) continue;
                int s0 = pslot[u], s1, s2;
                Tree::other_slots(s0, s1, s2);
                combine_views(view_node(tree.nbr[u][s1], tree.rslot[u][s1]),
                              tree.edges[tree.eid[u][s1]].len,
                              view_node(tree.nbr[u][s2], tree.rslot[u][s2]),
                              tree.edges[tree.eid[u][s2]].len,
                              clv_3v(u, s0), true);
                valid_3v[static_cast<size_t>(u - N) * 3 + s0] = 1;
            }
            for (int s0 = 0; s0 < 3; ++s0) {
                int s1, s2;
                Tree::other_slots(s0, s1, s2);
                combine_views(view_node(tree.nbr[root][s1], tree.rslot[root][s1]),
                              tree.edges[tree.eid[root][s1]].len,
                              view_node(tree.nbr[root][s2], tree.rslot[root][s2]),
                              tree.edges[tree.eid[root][s2]].len,
                              clv_3v(root, s0), true);
                valid_3v[static_cast<size_t>(root - N) * 3 + s0] = 1;
            }
            for (size_t idx = 1; idx < order.size(); ++idx) {
                int u = order[idx];
                if (tree.is_tip(u)) continue;
                int s0 = pslot[u], s1, s2;
                Tree::other_slots(s0, s1, s2);
                auto vp = view_node(tree.nbr[u][s0], tree.rslot[u][s0]);
                double lp = tree.edges[tree.eid[u][s0]].len;
                auto v1 = view_node(tree.nbr[u][s1], tree.rslot[u][s1]);
                double l1 = tree.edges[tree.eid[u][s1]].len;
                auto v2 = view_node(tree.nbr[u][s2], tree.rslot[u][s2]);
                double l2 = tree.edges[tree.eid[u][s2]].len;
                combine_views(vp, lp, v2, l2, clv_3v(u, s1), true);
                valid_3v[static_cast<size_t>(u - N) * 3 + s1] = 1;
                combine_views(vp, lp, v1, l1, clv_3v(u, s2), true);
                valid_3v[static_cast<size_t>(u - N) * 3 + s2] = 1;
            }
        }
        fresh_invalid = false;
    }

    // Invalidate all directed views whose subtrees cross edge e (for Mode B local updates!)
    void invalidate_crossing_edge(const Tree& tree, int e) {
        if (!full_3view) {
            // In Mode A, invalidate all nodes whose orient does not point toward e?
            // Safer & O(N) trivial if needed, OR when virtual root IS at e, 0 nodes need invalidation!
            return;
        }
        // Any directed view entering node w at slot s_in (so looking away from s1 and s2) depends on edge e!
        // Walk outward from both endpoints of e: entering node v at slot r invalidates (v, s1) and (v, s2)!
        std::vector<std::pair<int, int>> st;
        st.reserve(tree.n_nodes);
        const auto& ed = tree.edges[e];
        if (!tree.is_tip(ed.u)) st.push_back({ed.u, ed.su});
        if (!tree.is_tip(ed.v)) st.push_back({ed.v, ed.sv});
        while (!st.empty()) {
            auto [u, s_in] = st.back();
            st.pop_back();
            int s1, s2;
            Tree::other_slots(s_in, s1, s2);
            if (valid_3v[static_cast<size_t>(u - N) * 3 + s1]) {
                valid_3v[static_cast<size_t>(u - N) * 3 + s1] = 0;
                int v1 = tree.nbr[u][s1];
                if (!tree.is_tip(v1)) st.push_back({v1, tree.rslot[u][s1]});
            }
            if (valid_3v[static_cast<size_t>(u - N) * 3 + s2]) {
                valid_3v[static_cast<size_t>(u - N) * 3 + s2] = 0;
                int v2 = tree.nbr[u][s2];
                if (!tree.is_tip(v2)) st.push_back({v2, tree.rslot[u][s2]});
            }
        }
    }

    // Helper: log-likelihood contribution of a single non-gap side (when the other side is all-gap at site p)
    inline double single_side_site_ll(const SideView<Real>& S, int p) const {
        const double* freqs = model.freqs.data();
        const double* cw = model.cat_weights.data();
        double pinv = model.pinv;
        int8_t cst = msa.pat_const[p];

        if (S.is_tip) {
            uint8_t st = S.tip_states[p];
            double prob = 0.0;
            if (st < M) {
                prob = freqs[st];
            } else {
                uint32_t mask = msa.state_mask[st];
                for (int i = 0; i < M; ++i) if (mask & (1u << i)) prob += freqs[i];
            }
            return std::log(std::max(prob, 1e-300));
        }

        const Real* vp = S.vals + static_cast<size_t>(p) * NUM_CATS * M;
        const int32_t* scp = S.scale + static_cast<size_t>(p) * NUM_CATS;
        int32_t s_min = scp[0];
        for (int g = 1; g < NUM_CATS; ++g) if (scp[g] < s_min) s_min = scp[g];
        double sum = 0.0;
        for (int g = 0; g < NUM_CATS; ++g) {
            const Real* vg = vp + g * M;
            double dot = 0.0;
            for (int i = 0; i < M; ++i) dot += freqs[i] * static_cast<double>(vg[i]);
            sum += cw[g] * dot * fast_neg_pow2_d(scp[g] - s_min);
        }
        double log_var = std::log(std::max(sum, 1e-300)) - static_cast<double>(s_min) * LN2;
        if (pinv > 0.0 && cst >= 0) {
            double log_inv = std::log(std::max(pinv * freqs[cst], 1e-300));
            double mx = std::max(log_var, log_inv);
            return mx + std::log(std::exp(log_var - mx) + std::exp(log_inv - mx));
        }
        return log_var;
    }

    // Fast single-t log-likelihood evaluation on edge (A, B) with branch length t (ONLY 1 matvec per internal site!)
    double eval_views_like(const SideView<Real>& A, const SideView<Real>& B, double t,
                           bool allow_omp = true) const {
        // Ensure if one is tip, it is A (so we only matvec B!)
        if (!A.is_tip && B.is_tip) return eval_views_like(B, A, t, allow_omp);

        Real P_col[NUM_CATS * 400];
        Real P_tip[NUM_CATS * 24 * 20];
        model.compute_P<Real>(t, P_col, A.is_tip ? P_tip : nullptr);

        const int M_loc = M;
        const int P_loc = P;
        const int W_loc = W;
        const int nt = model.num_tip_states;
        const double* freqs = model.freqs.data();
        const double* cw = model.cat_weights.data();
        const double pinv = model.pinv;
        const int* weights = msa.pat_weight.data();
        const int8_t* pconst = msa.pat_const.data();
        const bool par = allow_omp && use_site_omp;

        double total_ll = 0.0;

        #pragma omp parallel for schedule(static) reduction(+:total_ll) if(par) num_threads(threads)
        for (int w = 0; w < W_loc; ++w) {
            uint64_t ga = A.gap_mask[w];
            uint64_t gb = B.gap_mask[w];
            if ((ga & gb) == ~0ULL) continue;
            int p_start = w << 6;
            int p_end = std::min(p_start + 64, P_loc);
            Real tmp[20];
            for (int p = p_start; p < p_end; ++p) {
                uint64_t bit = 1ULL << (p & 63);
                bool a_gap = (ga & bit) != 0;
                bool b_gap = (gb & bit) != 0;
                if (a_gap && b_gap) continue;
                if (a_gap) {
                    total_ll += weights[p] * single_side_site_ll(B, p);
                    continue;
                }
                if (b_gap) {
                    total_ll += weights[p] * single_side_site_ll(A, p);
                    continue;
                }

                double log_var;
                if (A.is_tip && B.is_tip) {
                    uint8_t sta = A.tip_states[p];
                    uint8_t stb = B.tip_states[p];
                    uint32_t mask_b = msa.state_mask[stb];
                    double sum = 0.0;
                    for (int g = 0; g < NUM_CATS; ++g) {
                        const Real* pa = P_tip + (g * nt + sta) * M_loc;
                        double dot = 0.0;
                        if (stb < M_loc) {
                            dot = freqs[stb] * static_cast<double>(pa[stb]);
                        } else {
                            for (int i = 0; i < M_loc; ++i)
                                if (mask_b & (1u << i)) dot += freqs[i] * static_cast<double>(pa[i]);
                        }
                        sum += cw[g] * dot;
                    }
                    log_var = std::log(std::max(sum, 1e-300));
                } else if (A.is_tip) {
                    // A is tip, B is internal: sum_i pi_i * (P_tip_A)_i * B_i -> ZERO matvecs!!
                    uint8_t sta = A.tip_states[p];
                    const Real* bp = B.vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    const int32_t* bsc = B.scale + static_cast<size_t>(p) * NUM_CATS;
                    int32_t s_min = bsc[0];
                    for (int g = 1; g < NUM_CATS; ++g) if (bsc[g] < s_min) s_min = bsc[g];
                    double sum = 0.0;
                    for (int g = 0; g < NUM_CATS; ++g) {
                        const Real* pa = P_tip + (g * nt + sta) * M_loc;
                        const Real* bg = bp + g * M_loc;
                        double dot = 0.0;
                        for (int i = 0; i < M_loc; ++i) {
                            dot += freqs[i] * static_cast<double>(pa[i]) * static_cast<double>(bg[i]);
                        }
                        sum += cw[g] * dot * fast_neg_pow2_d(bsc[g] - s_min);
                    }
                    log_var = std::log(std::max(sum, 1e-300)) - static_cast<double>(s_min) * LN2;
                } else {
                    // Both internal: ONLY 1 matvec (P * B), dot with pi * A!
                    const Real* ap = A.vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    const int32_t* asc = A.scale + static_cast<size_t>(p) * NUM_CATS;
                    const Real* bp = B.vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                    const int32_t* bsc = B.scale + static_cast<size_t>(p) * NUM_CATS;
                    int32_t sc_sum[NUM_CATS];
                    int32_t s_min = asc[0] + bsc[0];
                    sc_sum[0] = s_min;
                    for (int g = 1; g < NUM_CATS; ++g) {
                        sc_sum[g] = asc[g] + bsc[g];
                        if (sc_sum[g] < s_min) s_min = sc_sum[g];
                    }
                    double sum = 0.0;
                    for (int g = 0; g < NUM_CATS; ++g) {
                        matvec_col_M(P_col + g * M_loc * M_loc, bp + g * M_loc, tmp, M_loc);
                        const Real* ag = ap + g * M_loc;
                        double dot = 0.0;
                        for (int i = 0; i < M_loc; ++i) {
                            dot += freqs[i] * static_cast<double>(ag[i]) * static_cast<double>(tmp[i]);
                        }
                        sum += cw[g] * dot * fast_neg_pow2_d(sc_sum[g] - s_min);
                    }
                    log_var = std::log(std::max(sum, 1e-300)) - static_cast<double>(s_min) * LN2;
                }

                double site_ll = log_var;
                if (pinv > 0.0 && pconst[p] >= 0) {
                    double log_inv = std::log(std::max(pinv * freqs[pconst[p]], 1e-300));
                    double mx = std::max(log_var, log_inv);
                    site_ll = mx + std::log(std::exp(log_var - mx) + std::exp(log_inv - mx));
                }
                total_ll += weights[p] * site_ll;
            }
        }
        return total_ll;
    }

    // Evaluate total tree log-likelihood (uses centroid-rooted level-parallel postorder when freshly invalidated!)
    double eval_tree_like(const Tree& tree, int e = 0) {
        if (N < 2) return 0.0;
        if (fresh_invalid && !use_site_omp && threads > 1 && N >= 32) {
            int root = find_centroid(tree);
            // BFS from centroid to build depth levels
            std::vector<int> parent(tree.n_nodes, -1), pslot(tree.n_nodes, -1), depth(tree.n_nodes, 0);
            std::vector<int> order;
            order.reserve(tree.n_nodes);
            parent[root] = root;
            order.push_back(root);
            int max_d = 0;
            for (size_t i = 0; i < order.size(); ++i) {
                int u = order[i];
                for (int s = 0; s < tree.deg[u]; ++s) {
                    int v = tree.nbr[u][s];
                    if (parent[v] == -1) {
                        parent[v] = u;
                        pslot[v] = tree.rslot[u][s];
                        depth[v] = depth[u] + 1;
                        if (depth[v] > max_d) max_d = depth[v];
                        order.push_back(v);
                    }
                }
            }
            std::vector<std::vector<int>> levels(max_d + 1);
            for (int u : order) {
                if (!tree.is_tip(u)) levels[depth[u]].push_back(u);
            }
            // Level-by-level parallel bottom-up postorder for all non-root internal nodes
            for (int d = max_d; d >= 1; --d) {
                const auto& lv = levels[d];
                #pragma omp parallel for schedule(static) if(lv.size() >= 6) num_threads(threads)
                for (size_t idx = 0; idx < lv.size(); ++idx) {
                    int u = lv[idx];
                    int s0 = pslot[u], s1, s2;
                    Tree::other_slots(s0, s1, s2);
                    CLVBuffer<Real>& dst = full_3view ? clv_3v(u, s0) : clv_c(u);
                    combine_views(view_node(tree.nbr[u][s1], tree.rslot[u][s1]),
                                  tree.edges[tree.eid[u][s1]].len,
                                  view_node(tree.nbr[u][s2], tree.rslot[u][s2]),
                                  tree.edges[tree.eid[u][s2]].len,
                                  dst, false);
                    if (full_3view) valid_3v[static_cast<size_t>(u - N) * 3 + s0] = 1;
                    else orient_c[u - N] = static_cast<int8_t>(s0);
                }
            }
            // Combine slot 1 & slot 2 of root into (root, slot 0), then evaluate across root's edge 0!
            CLVBuffer<Real>& rdst = full_3view ? clv_3v(root, 0) : clv_c(root);
            combine_views(view_node(tree.nbr[root][1], tree.rslot[root][1]),
                          tree.edges[tree.eid[root][1]].len,
                          view_node(tree.nbr[root][2], tree.rslot[root][2]),
                          tree.edges[tree.eid[root][2]].len,
                          rdst, false);
            if (full_3view) valid_3v[static_cast<size_t>(root - N) * 3 + 0] = 1;
            else orient_c[root - N] = 0;
            fresh_invalid = false;
            int c0 = tree.nbr[root][0], r0 = tree.rslot[root][0], er0 = tree.eid[root][0];
            return eval_views_like(view_node(root, 0), view_node(c0, r0), tree.edges[er0].len, false);
        }
        const auto& ed = tree.edges[e];
        ensure_clv(tree, ed.u, ed.su);
        ensure_clv(tree, ed.v, ed.sv);
        return eval_views_like(view_node(ed.u, ed.su), view_node(ed.v, ed.sv), ed.len);
    }

    // Pre-project a SideView into eigenbasis ONCE (for SPR reuse across many candidate edges!)
    void preproject_view(const SideView<Real>& S, PreProjectedCLV& out, bool allow_omp = true) const {
        out.is_tip = S.is_tip;
        out.tip_states = S.tip_states;
        out.gap_mask = S.gap_mask;
        out.scale = S.scale;
        if (S.is_tip) return;
        out.proj.resize(static_cast<size_t>(P) * NUM_CATS * M);
        const double* UinvT = model.UinvT.data();
        const int M_loc = M, P_loc = P, W_loc = W;
        const bool par = allow_omp && use_site_omp;
        #pragma omp parallel for schedule(static) if(par) num_threads(threads)
        for (int w = 0; w < W_loc; ++w) {
            uint64_t gmask = S.gap_mask[w];
            if (gmask == ~0ULL) continue;
            int ps = w << 6, pe = std::min(ps + 64, P_loc);
            for (int p = ps; p < pe; ++p) {
                if (gmask & (1ULL << (p & 63))) continue;
                const Real* vp = S.vals + static_cast<size_t>(p) * NUM_CATS * M_loc;
                double* dp = out.proj.data() + static_cast<size_t>(p) * NUM_CATS * M_loc;
                for (int g = 0; g < NUM_CATS; ++g) {
                    project_eigen_M(UinvT, vp + g * M_loc, dp + g * M_loc, M_loc);
                }
            }
        }
    }

    // Prepare EdgeSpectral from two SideViews (or one PreProjectedCLV + one SideView!)
    void prepare_spectral(const SideView<Real>& A, const SideView<Real>& B,
                          EdgeSpectral& sp, bool allow_omp = true) const {
        const int M_loc = M, P_loc = P, W_loc = W;
        const double* UinvT = model.UinvT.data();
        const double* tip_proj = model.tip_proj.data();
        const int* weights = msa.pat_weight.data();

        // Pass 1: collect active patterns and constant single-side gap likelihood (parallelized when site_omp!)
        sp.active_pat.clear();
        sp.active_pat.reserve(P_loc);
        double cll = 0.0;
        const bool par_p1 = allow_omp && use_site_omp && (W_loc >= 32);

        if (par_p1) {
            // Fast scan of active patterns (integer bit ops only) + parallel single-side LL reduction!
            for (int w = 0; w < W_loc; ++w) {
                uint64_t any_g = A.gap_mask[w] | B.gap_mask[w];
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                if (any_g == 0ULL) {
                    for (int p = ps; p < pe; ++p) sp.active_pat.push_back(p);
                } else if (any_g != ~0ULL) {
                    uint64_t act = ~any_g;
                    while (act) {
                        int b = __builtin_ctzll(act);
                        int p = ps + b;
                        if (p < pe) sp.active_pat.push_back(p);
                        act &= act - 1;
                    }
                }
            }
            #pragma omp parallel for schedule(static) reduction(+:cll) num_threads(threads)
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = A.gap_mask[w];
                uint64_t gb = B.gap_mask[w];
                uint64_t one_g = ga ^ gb;
                if (!one_g) continue;
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                while (one_g) {
                    int b = __builtin_ctzll(one_g);
                    int p = ps + b;
                    if (p < pe) {
                        if (ga & (1ULL << b)) cll += weights[p] * single_side_site_ll(B, p);
                        else cll += weights[p] * single_side_site_ll(A, p);
                    }
                    one_g &= one_g - 1;
                }
            }
        } else {
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = A.gap_mask[w];
                uint64_t gb = B.gap_mask[w];
                uint64_t any_g = ga | gb;
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                if (any_g == 0ULL) {
                    for (int p = ps; p < pe; ++p) sp.active_pat.push_back(p);
                } else if ((ga & gb) != ~0ULL) {
                    for (int p = ps; p < pe; ++p) {
                        uint64_t bit = 1ULL << (p & 63);
                        bool ag = (ga & bit) != 0;
                        bool bg = (gb & bit) != 0;
                        if (!ag && !bg) {
                            sp.active_pat.push_back(p);
                        } else if (ag && !bg) {
                            cll += weights[p] * single_side_site_ll(B, p);
                        } else if (!ag && bg) {
                            cll += weights[p] * single_side_site_ll(A, p);
                        }
                    }
                }
            }
        }

        sp.const_ll = cll;
        sp.n_active = static_cast<int>(sp.active_pat.size());
        sp.C.resize(static_cast<size_t>(sp.n_active) * NUM_CATS * M_loc);
        sp.scale_sum.resize(static_cast<size_t>(sp.n_active) * NUM_CATS);

        const bool par = allow_omp && use_site_omp && (sp.n_active >= 256);
        const int na = sp.n_active;
        const int* apats = sp.active_pat.data();
        double* C_out = sp.C.data();
        int32_t* sc_out = sp.scale_sum.data();

        #pragma omp parallel for schedule(static) if(par) num_threads(threads)
        for (int idx = 0; idx < na; ++idx) {
            int p = apats[idx];
            double pa[20], pb[20];
            double* C_site = C_out + static_cast<size_t>(idx) * NUM_CATS * M_loc;
            int32_t* sc_site = sc_out + static_cast<size_t>(idx) * NUM_CATS;

            const double* tpa = A.is_tip ? (tip_proj + A.tip_states[p] * M_loc) : nullptr;
            const double* tpb = B.is_tip ? (tip_proj + B.tip_states[p] * M_loc) : nullptr;

            for (int g = 0; g < NUM_CATS; ++g) {
                const double* ua;
                int32_t sa = 0;
                if (A.is_tip) {
                    ua = tpa;
                } else {
                    project_eigen_M(UinvT, A.vals + (static_cast<size_t>(p) * NUM_CATS + g) * M_loc, pa, M_loc);
                    ua = pa;
                    sa = A.scale[static_cast<size_t>(p) * NUM_CATS + g];
                }
                const double* ub;
                int32_t sb = 0;
                if (B.is_tip) {
                    ub = tpb;
                } else {
                    project_eigen_M(UinvT, B.vals + (static_cast<size_t>(p) * NUM_CATS + g) * M_loc, pb, M_loc);
                    ub = pb;
                    sb = B.scale[static_cast<size_t>(p) * NUM_CATS + g];
                }
                double* cg = C_site + g * M_loc;
                for (int k = 0; k < M_loc; ++k) cg[k] = ua[k] * ub[k];
                sc_site[g] = sa + sb;
            }
        }
    }

    // Prepare EdgeSpectral using an already pre-projected subtree A and a SideView B (HALF the projections!)
    void prepare_spectral_preproj(const PreProjectedCLV& A, const SideView<Real>& B,
                                  EdgeSpectral& sp, bool allow_omp = true) const {
        const int M_loc = M, P_loc = P, W_loc = W;
        const double* UinvT = model.UinvT.data();
        const double* tip_proj = model.tip_proj.data();
        const int* weights = msa.pat_weight.data();

        // Build lightweight SideView for A's gap/single-side evaluation
        SideView<Real> Asv;
        Asv.is_tip = A.is_tip;
        Asv.tip_states = A.tip_states;
        Asv.gap_mask = A.gap_mask;

        sp.active_pat.clear();
        sp.active_pat.reserve(P_loc);
        double cll = 0.0;
        const double* freqs = model.freqs.data();
        const double* cw = model.cat_weights.data();
        const double pinv = model.pinv;

        // Precompute pi_proj[k] = sum_i pi_i * U[i, k] = (Uinv * 1)_k? Wait:
        // sum_i pi_i * L(i) = (Uinv * 1)^T (Uinv * L) = sum_k (sum_i Uinv[k, i]) * (Uinv * L)_k!
        // Because Uinv = V^T * D, Uinv^T * Uinv = D * V * V^T * D = D^2 = diag(pi)!
        // Let's verify: (Uinv * 1)_k = tip_proj[gap_state * M + k]!
        const double* one_proj = tip_proj + msa.gap_state * M_loc;

        const bool par_p1 = allow_omp && use_site_omp && (W_loc >= 32);
        if (par_p1) {
            for (int w = 0; w < W_loc; ++w) {
                uint64_t any_g = A.gap_mask[w] | B.gap_mask[w];
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                if (any_g == 0ULL) {
                    for (int p = ps; p < pe; ++p) sp.active_pat.push_back(p);
                } else if (any_g != ~0ULL) {
                    uint64_t act = ~any_g;
                    while (act) {
                        int b = __builtin_ctzll(act);
                        int p = ps + b;
                        if (p < pe) sp.active_pat.push_back(p);
                        act &= act - 1;
                    }
                }
            }
            #pragma omp parallel for schedule(static) reduction(+:cll) num_threads(threads)
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = A.gap_mask[w];
                uint64_t gb = B.gap_mask[w];
                uint64_t one_g = ga ^ gb;
                if (!one_g) continue;
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                while (one_g) {
                    int b = __builtin_ctzll(one_g);
                    int p = ps + b;
                    if (p < pe) {
                        if (ga & (1ULL << b)) {
                            cll += weights[p] * single_side_site_ll(B, p);
                        } else if (A.is_tip) {
                            cll += weights[p] * single_side_site_ll(Asv, p);
                        } else {
                            const double* ap = A.proj.data() + static_cast<size_t>(p) * NUM_CATS * M_loc;
                            const int32_t* scp = A.scale + static_cast<size_t>(p) * NUM_CATS;
                            int32_t s_min = scp[0];
                            for (int g = 1; g < NUM_CATS; ++g) if (scp[g] < s_min) s_min = scp[g];
                            double sum = 0.0;
                            for (int g = 0; g < NUM_CATS; ++g) {
                                const double* agp = ap + g * M_loc;
                                double dot = 0.0;
                                for (int k = 0; k < M_loc; ++k) dot += one_proj[k] * agp[k];
                                sum += cw[g] * dot * fast_neg_pow2_d(scp[g] - s_min);
                            }
                            double lv = std::log(std::max(sum, 1e-300)) - static_cast<double>(s_min) * LN2;
                            if (pinv > 0.0 && msa.pat_const[p] >= 0) {
                                double li = std::log(std::max(pinv * freqs[msa.pat_const[p]], 1e-300));
                                double mx = std::max(lv, li);
                                lv = mx + std::log(std::exp(lv - mx) + std::exp(li - mx));
                            }
                            cll += weights[p] * lv;
                        }
                    }
                    one_g &= one_g - 1;
                }
            }
        } else {
            for (int w = 0; w < W_loc; ++w) {
                uint64_t ga = A.gap_mask[w];
                uint64_t gb = B.gap_mask[w];
                uint64_t any_g = ga | gb;
                int ps = w << 6;
                int pe = std::min(ps + 64, P_loc);
                if (any_g == 0ULL) {
                    for (int p = ps; p < pe; ++p) sp.active_pat.push_back(p);
                } else if ((ga & gb) != ~0ULL) {
                    for (int p = ps; p < pe; ++p) {
                        uint64_t bit = 1ULL << (p & 63);
                        bool ag = (ga & bit) != 0;
                        bool bg = (gb & bit) != 0;
                        if (!ag && !bg) {
                            sp.active_pat.push_back(p);
                        } else if (ag && !bg) {
                            cll += weights[p] * single_side_site_ll(B, p);
                        } else if (!ag && bg) {
                            if (A.is_tip) {
                                cll += weights[p] * single_side_site_ll(Asv, p);
                            } else {
                                const double* ap = A.proj.data() + static_cast<size_t>(p) * NUM_CATS * M_loc;
                                const int32_t* scp = A.scale + static_cast<size_t>(p) * NUM_CATS;
                                int32_t s_min = scp[0];
                                for (int g = 1; g < NUM_CATS; ++g) if (scp[g] < s_min) s_min = scp[g];
                                double sum = 0.0;
                                for (int g = 0; g < NUM_CATS; ++g) {
                                    const double* agp = ap + g * M_loc;
                                    double dot = 0.0;
                                    for (int k = 0; k < M_loc; ++k) dot += one_proj[k] * agp[k];
                                    sum += cw[g] * dot * fast_neg_pow2_d(scp[g] - s_min);
                                }
                                double lv = std::log(std::max(sum, 1e-300)) - static_cast<double>(s_min) * LN2;
                                if (pinv > 0.0 && msa.pat_const[p] >= 0) {
                                    double li = std::log(std::max(pinv * freqs[msa.pat_const[p]], 1e-300));
                                    double mx = std::max(lv, li);
                                    lv = mx + std::log(std::exp(lv - mx) + std::exp(li - mx));
                                }
                                cll += weights[p] * lv;
                            }
                        }
                    }
                }
            }
        }

        sp.const_ll = cll;
        sp.n_active = static_cast<int>(sp.active_pat.size());
        sp.C.resize(static_cast<size_t>(sp.n_active) * NUM_CATS * M_loc);
        sp.scale_sum.resize(static_cast<size_t>(sp.n_active) * NUM_CATS);

        const bool par = allow_omp && use_site_omp && (sp.n_active >= 256);
        const int na = sp.n_active;
        const int* apats = sp.active_pat.data();
        double* C_out = sp.C.data();
        int32_t* sc_out = sp.scale_sum.data();

        #pragma omp parallel for schedule(static) if(par) num_threads(threads)
        for (int idx = 0; idx < na; ++idx) {
            int p = apats[idx];
            double pb[20];
            double* C_site = C_out + static_cast<size_t>(idx) * NUM_CATS * M_loc;
            int32_t* sc_site = sc_out + static_cast<size_t>(idx) * NUM_CATS;
            const double* tpa = A.is_tip ? (tip_proj + A.tip_states[p] * M_loc) : nullptr;
            const double* tpb = B.is_tip ? (tip_proj + B.tip_states[p] * M_loc) : nullptr;

            for (int g = 0; g < NUM_CATS; ++g) {
                const double* ua = A.is_tip ? tpa : (A.proj.data() + (static_cast<size_t>(p) * NUM_CATS + g) * M_loc);
                int32_t sa = A.is_tip ? 0 : A.scale[static_cast<size_t>(p) * NUM_CATS + g];
                const double* ub;
                int32_t sb = 0;
                if (B.is_tip) {
                    ub = tpb;
                } else {
                    project_eigen_M(UinvT, B.vals + (static_cast<size_t>(p) * NUM_CATS + g) * M_loc, pb, M_loc);
                    ub = pb;
                    sb = B.scale[static_cast<size_t>(p) * NUM_CATS + g];
                }
                double* cg = C_site + g * M_loc;
                for (int k = 0; k < M_loc; ++k) cg[k] = ua[k] * ub[k];
                sc_site[g] = sa + sb;
            }
        }
    }

    // Evaluate ll, d1, d2 at branch length t from precomputed EdgeSpectral (20x faster than matvec!)
    void eval_spectral_d2(const EdgeSpectral& sp, double t,
                          double& ll_out, double& d1_out, double& d2_out,
                          bool allow_omp = true) const {
        const int M_loc = M;
        const int na = sp.n_active;
        if (na == 0) {
            ll_out = sp.const_ll;
            d1_out = 0.0;
            d2_out = 0.0;
            return;
        }

        double ex[NUM_CATS * 20];
        double dex[NUM_CATS * 20];
        double d2ex[NUM_CATS * 20];
        for (int g = 0; g < NUM_CATS; ++g) {
            double r = model.cat_rates[g];
            for (int k = 0; k < M_loc; ++k) {
                double lr = model.evals[k] * r;
                double e = std::exp(lr * t);
                ex[g * M_loc + k] = e;
                dex[g * M_loc + k] = lr * e;
                d2ex[g * M_loc + k] = lr * lr * e;
            }
        }

        const double* cw = model.cat_weights.data();
        const double* freqs = model.freqs.data();
        const double pinv = model.pinv;
        const int* weights = msa.pat_weight.data();
        const int8_t* pconst = msa.pat_const.data();
        const int* apats = sp.active_pat.data();
        const double* C_ptr = sp.C.data();
        const int32_t* sc_ptr = sp.scale_sum.data();

        double sum_ll = 0.0, sum_d1 = 0.0, sum_d2 = 0.0;
        const bool par = allow_omp && use_site_omp && (na >= 512);

        #pragma omp parallel for schedule(static) reduction(+:sum_ll,sum_d1,sum_d2) if(par) num_threads(threads)
        for (int idx = 0; idx < na; ++idx) {
            int p = apats[idx];
            double w = static_cast<double>(weights[p]);
            const double* Cs = C_ptr + static_cast<size_t>(idx) * NUM_CATS * M_loc;
            const int32_t* sc = sc_ptr + static_cast<size_t>(idx) * NUM_CATS;

            int32_t s_min = sc[0];
            for (int g = 1; g < NUM_CATS; ++g) if (sc[g] < s_min) s_min = sc[g];

            double L_var = 0.0, dL_var = 0.0, d2L_var = 0.0;
            for (int g = 0; g < NUM_CATS; ++g) {
                double rs = fast_neg_pow2_d(sc[g] - s_min);
                if (rs == 0.0) continue;
                const double* cg = Cs + g * M_loc;
                const double* eg = ex + g * M_loc;
                const double* deg = dex + g * M_loc;
                const double* d2eg = d2ex + g * M_loc;

                double f0 = 0.0, f1 = 0.0, f2 = 0.0;
#ifdef __AVX2__
                if (M_loc == 4) {
                    __m256d vc = _mm256_loadu_pd(cg);
                    f0 = hsum256_pd(_mm256_mul_pd(vc, _mm256_loadu_pd(eg)));
                    f1 = hsum256_pd(_mm256_mul_pd(vc, _mm256_loadu_pd(deg)));
                    f2 = hsum256_pd(_mm256_mul_pd(vc, _mm256_loadu_pd(d2eg)));
                } else {
                    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
                    for (int k = 0; k < 20; k += 4) {
                        __m256d vc = _mm256_loadu_pd(cg + k);
                        s0 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(eg + k), s0);
                        s1 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(deg + k), s1);
                        s2 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(d2eg + k), s2);
                    }
                    f0 = hsum256_pd(s0);
                    f1 = hsum256_pd(s1);
                    f2 = hsum256_pd(s2);
                }
#else
                for (int k = 0; k < M_loc; ++k) {
                    double ck = cg[k];
                    f0 += ck * eg[k];
                    f1 += ck * deg[k];
                    f2 += ck * d2eg[k];
                }
#endif
                double wrs = cw[g] * rs;
                L_var += wrs * f0;
                dL_var += wrs * f1;
                d2L_var += wrs * f2;
            }

            if (L_var <= 1e-280) {
                double log_var = std::log(1e-280) - static_cast<double>(s_min) * LN2;
                if (pinv > 0.0 && pconst[p] >= 0) {
                    double log_inv = std::log(std::max(pinv * freqs[pconst[p]], 1e-300));
                    double mx = std::max(log_var, log_inv);
                    sum_ll += w * (mx + std::log(std::exp(log_var - mx) + std::exp(log_inv - mx)));
                } else {
                    sum_ll += w * log_var;
                }
                continue;
            }
            double invL = 1.0 / L_var;
            double log_var = std::log(L_var) - static_cast<double>(s_min) * LN2;

            if (pinv > 0.0 && pconst[p] >= 0) {
                double log_inv = std::log(std::max(pinv * freqs[pconst[p]], 1e-300));
                double mx = std::max(log_var, log_inv);
                double ev = std::exp(log_var - mx);
                double ei = std::exp(log_inv - mx);
                double Z = ev + ei;
                double frac = ev / Z;
                double r1 = frac * dL_var * invL;
                double r2 = frac * d2L_var * invL - r1 * r1;
                sum_ll += w * (mx + std::log(Z));
                sum_d1 += w * r1;
                sum_d2 += w * r2;
            } else {
                double r1 = dL_var * invL;
                double r2 = d2L_var * invL - r1 * r1;
                sum_ll += w * log_var;
                sum_d1 += w * r1;
                sum_d2 += w * r2;
            }
        }

        ll_out = sp.const_ll + sum_ll;
        d1_out = sum_d1;
        d2_out = sum_d2;
    }

    // Safeguarded Newton-Raphson branch length optimization on precomputed EdgeSpectral.
    // Returns {best_t, best_ll}.
    std::pair<double, double> optimize_spectral_nr(const EdgeSpectral& sp, double t_init,
                                                   int max_iter = 8, double tol = 1e-5,
                                                   bool allow_omp = true) const {
        double t = std::clamp(t_init, BL_MIN, BL_MAX);
        double ll, d1, d2;
        eval_spectral_d2(sp, t, ll, d1, d2, allow_omp);
        double best_t = t, best_ll = ll;

        // Quick boundary check at t_min if slope strongly negative near 0
        if (t <= BL_MIN * 1.5 && d1 <= 0.0) return {BL_MIN, ll};

        for (int iter = 0; iter < max_iter; ++iter) {
            if (std::fabs(d1) < 1e-5) break;
            if (t <= BL_MIN && d1 <= 0.0) break;
            if (t >= BL_MAX && d1 >= 0.0) break;

            double step;
            if (d2 < -1e-12) {
                step = -d1 / d2;
                // Dampen huge jumps in log-scale / multiplicative bounds
                double max_up = std::max(0.25, t * 3.0);
                double max_dn = std::max(0.5 * t, t - BL_MIN);
                if (step > max_up) step = max_up;
                if (step < -max_dn) step = -max_dn;
            } else {
                // Non-concave region: step along gradient direction
                step = (d1 > 0.0) ? std::min(std::max(0.05, t), BL_MAX - t)
                                  : -std::min(0.5 * t, t - BL_MIN);
            }

            double t_try = std::clamp(t + step, BL_MIN, BL_MAX);
            if (std::fabs(t_try - t) < std::max(tol * 0.1, 1e-8)) break;

            double ll_try, d1_try, d2_try;
            eval_spectral_d2(sp, t_try, ll_try, d1_try, d2_try, allow_omp);

            // Backtrack if overshot
            int bt = 0;
            while (ll_try < ll - 1e-9 && bt < 4) {
                step *= 0.5;
                t_try = std::clamp(t + step, BL_MIN, BL_MAX);
                eval_spectral_d2(sp, t_try, ll_try, d1_try, d2_try, allow_omp);
                ++bt;
            }

            if (ll_try > best_ll) {
                best_ll = ll_try;
                best_t = t_try;
            }
            if (ll_try <= ll + 1e-9 && std::fabs(t_try - t) < tol) break;
            double dt = std::fabs(t_try - t);
            t = t_try;
            ll = ll_try;
            d1 = d1_try;
            d2 = d2_try;
            if (dt < std::max(tol, tol * t)) break;
        }

        // Extra check at BL_MIN if optimum is very close to 0 and still decreasing
        if (best_t > BL_MIN && best_t < 1e-4 && d1 < -1e-3) {
            double ll0, d10, d20;
            eval_spectral_d2(sp, BL_MIN, ll0, d10, d20, allow_omp);
            if (ll0 > best_ll) { best_t = BL_MIN; best_ll = ll0; }
        }
        return {best_t, best_ll};
    }

    // Optimize branch length between two SideViews directly
    std::pair<double, double> optimize_views(const SideView<Real>& A, const SideView<Real>& B,
                                             double t_init, EdgeSpectral& sp,
                                             int max_iter = 8, double tol = 1e-5,
                                             bool allow_omp = true) const {
        prepare_spectral(A, B, sp, allow_omp);
        return optimize_spectral_nr(sp, t_init, max_iter, tol, allow_omp);
    }
};

} // namespace sylvaml
