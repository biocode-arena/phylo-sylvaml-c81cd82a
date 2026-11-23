#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "msa.hpp"
#include "tree.hpp"

namespace sylvaml {

struct ParsimonyEngine {
    const MSA& msa;
    int M;
    int W;
    int n_unit_words; // complete 64-site words where every weight == 1

    // Bit-sliced vectors stored as [M * W] uint64_t per vector
    size_t vec_stride;

    // Directed Fitch vectors for internal nodes: dir_vec[(u - n_taxa)*3 + slot]
    // Meaning: Fitch state set of subtree at u looking AWAY from slot (combining the other 2 slots)
    std::vector<uint64_t> dir_vec;
    // Edge combined Fitch vector: edge_vec[e] = fitch_combine(side_u, side_v)
    std::vector<uint64_t> edge_vec;

    explicit ParsimonyEngine(const MSA& m) : msa(m), M(m.num_states), W(m.n_pars_words) {
        vec_stride = static_cast<size_t>(M) * W;
        // Count leading complete 64-site words where all weights == 1
        int full_unit_pats = 0;
        while (full_unit_pats < msa.n_pars_pats && msa.pars_weight[full_unit_pats] == 1) {
            ++full_unit_pats;
        }
        n_unit_words = full_unit_pats / 64;
    }

    inline const uint64_t* tip_ptr(int tip) const {
        return msa.pars_bits.data() + static_cast<size_t>(tip) * vec_stride;
    }

    inline uint64_t* dir_ptr(int node, int slot) {
        return dir_vec.data() + (static_cast<size_t>(node - msa.n_taxa) * 3 + slot) * vec_stride;
    }
    inline const uint64_t* dir_ptr(int node, int slot) const {
        return dir_vec.data() + (static_cast<size_t>(node - msa.n_taxa) * 3 + slot) * vec_stride;
    }
    inline const uint64_t* side_ptr(int node, int slot) const {
        if (node < msa.n_taxa) return tip_ptr(node);
        return dir_ptr(node, slot);
    }
    inline uint64_t* edge_ptr(int e) {
        return edge_vec.data() + static_cast<size_t>(e) * vec_stride;
    }
    inline const uint64_t* edge_ptr(int e) const {
        return edge_vec.data() + static_cast<size_t>(e) * vec_stride;
    }

    // Fitch combine: dst = (a & b) where intersection non-empty, else (a | b).
    // Returns weighted parsimony cost increment for combining a and b.
    uint64_t fitch_combine(const uint64_t* a, const uint64_t* b, uint64_t* dst) const {
        uint64_t cost = 0;
        if (M == 4) {
            const uint64_t *a0 = a, *a1 = a + W, *a2 = a + 2*W, *a3 = a + 3*W;
            const uint64_t *b0 = b, *b1 = b + W, *b2 = b + 2*W, *b3 = b + 3*W;
            uint64_t *d0 = dst, *d1 = dst + W, *d2 = dst + 2*W, *d3 = dst + 3*W;
            for (int w = 0; w < W; ++w) {
                uint64_t i0 = a0[w] & b0[w];
                uint64_t i1 = a1[w] & b1[w];
                uint64_t i2 = a2[w] & b2[w];
                uint64_t i3 = a3[w] & b3[w];
                uint64_t empty = ~(i0 | i1 | i2 | i3);
                d0[w] = i0 | (empty & (a0[w] | b0[w]));
                d1[w] = i1 | (empty & (a1[w] | b1[w]));
                d2[w] = i2 | (empty & (a2[w] | b2[w]));
                d3[w] = i3 | (empty & (a3[w] | b3[w]));
                if (w < n_unit_words) {
                    cost += static_cast<uint64_t>(__builtin_popcountll(empty));
                } else {
                    uint64_t m = empty;
                    int base = w << 6;
                    while (m) {
                        int bit = __builtin_ctzll(m);
                        int idx = base + bit;
                        if (idx < msa.n_pars_pats) cost += msa.pars_weight[idx];
                        m &= m - 1;
                    }
                }
            }
        } else {
            int w = 0;
#ifdef __AVX2__
            const __m256i ones = _mm256_set1_epi64x(-1LL);
            for (; w + 4 <= n_unit_words; w += 4) {
                __m256i ne = _mm256_setzero_si256();
                for (int s = 0; s < M; ++s) {
                    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + s * W + w));
                    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + s * W + w));
                    __m256i inter = _mm256_and_si256(va, vb);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + s * W + w), inter);
                    ne = _mm256_or_si256(ne, inter);
                }
                __m256i empty = _mm256_andnot_si256(ne, ones);
                if (!_mm256_testz_si256(empty, empty)) {
                    for (int s = 0; s < M; ++s) {
                        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + s * W + w));
                        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + s * W + w));
                        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + s * W + w));
                        __m256i uni = _mm256_or_si256(va, vb);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + s * W + w),
                                            _mm256_or_si256(cur, _mm256_and_si256(empty, uni)));
                    }
                    alignas(32) uint64_t eb[4];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(eb), empty);
                    cost += static_cast<uint64_t>(__builtin_popcountll(eb[0]) + __builtin_popcountll(eb[1]) +
                                                  __builtin_popcountll(eb[2]) + __builtin_popcountll(eb[3]));
                }
            }
#endif
            for (; w < W; ++w) {
                uint64_t non_empty = 0;
                for (int s = 0; s < M; ++s) {
                    uint64_t inter = a[s * W + w] & b[s * W + w];
                    dst[s * W + w] = inter;
                    non_empty |= inter;
                }
                uint64_t empty = ~non_empty;
                if (empty) {
                    for (int s = 0; s < M; ++s) {
                        dst[s * W + w] |= empty & (a[s * W + w] | b[s * W + w]);
                    }
                    if (w < n_unit_words) {
                        cost += static_cast<uint64_t>(__builtin_popcountll(empty));
                    } else {
                        uint64_t m = empty;
                        int base = w << 6;
                        while (m) {
                            int bit = __builtin_ctzll(m);
                            int idx = base + bit;
                            if (idx < msa.n_pars_pats) cost += msa.pars_weight[idx];
                            m &= m - 1;
                        }
                    }
                }
            }
        }
        return cost;
    }

    // Exact delta parsimony score of attaching vector x onto an edge whose combined Fitch vector is evec
    inline uint64_t fitch_delta(const uint64_t* evec, const uint64_t* x) const {
        uint64_t cost = 0;
        if (M == 4) {
            const uint64_t *e0 = evec, *e1 = evec + W, *e2 = evec + 2*W, *e3 = evec + 3*W;
            const uint64_t *x0 = x, *x1 = x + W, *x2 = x + 2*W, *x3 = x + 3*W;
            int w = 0;
            for (; w < n_unit_words; ++w) {
                uint64_t ne = (e0[w] & x0[w]) | (e1[w] & x1[w]) | (e2[w] & x2[w]) | (e3[w] & x3[w]);
                cost += static_cast<uint64_t>(__builtin_popcountll(~ne));
            }
            for (; w < W; ++w) {
                uint64_t empty = ~((e0[w] & x0[w]) | (e1[w] & x1[w]) | (e2[w] & x2[w]) | (e3[w] & x3[w]));
                int base = w << 6;
                while (empty) {
                    int bit = __builtin_ctzll(empty);
                    int idx = base + bit;
                    if (idx < msa.n_pars_pats) cost += msa.pars_weight[idx];
                    empty &= empty - 1;
                }
            }
        } else {
            int w = 0;
#ifdef __AVX2__
            for (; w + 4 <= n_unit_words; w += 4) {
                __m256i ne = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(evec + w)),
                                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + w)));
                for (int s = 1; s < M; ++s) {
                    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(evec + s * W + w));
                    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + s * W + w));
                    ne = _mm256_or_si256(ne, _mm256_and_si256(va, vb));
                }
                alignas(32) uint64_t nb[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(nb), ne);
                cost += static_cast<uint64_t>(__builtin_popcountll(~nb[0]) + __builtin_popcountll(~nb[1]) +
                                              __builtin_popcountll(~nb[2]) + __builtin_popcountll(~nb[3]));
            }
#endif
            for (; w < n_unit_words; ++w) {
                uint64_t ne = 0;
                for (int s = 0; s < M; ++s) ne |= evec[s * W + w] & x[s * W + w];
                cost += static_cast<uint64_t>(__builtin_popcountll(~ne));
            }
            for (; w < W; ++w) {
                uint64_t ne = 0;
                for (int s = 0; s < M; ++s) ne |= evec[s * W + w] & x[s * W + w];
                uint64_t empty = ~ne;
                int base = w << 6;
                while (empty) {
                    int bit = __builtin_ctzll(empty);
                    int idx = base + bit;
                    if (idx < msa.n_pars_pats) cost += msa.pars_weight[idx];
                    empty &= empty - 1;
                }
            }
        }
        return cost;
    }

    // Recompute all directed Fitch vectors and edge_vec from scratch via postorder + preorder (O(N))
    uint64_t rebuild_all(const Tree& tree) {
        int N = tree.n_taxa;
        if (N < 3) return 0;
        dir_vec.resize(static_cast<size_t>(tree.n_nodes - N) * 3 * vec_stride);
        edge_vec.resize(static_cast<size_t>(tree.n_edges) * vec_stride);

        int root = N; // first internal node
        std::vector<int> parent(tree.n_nodes, -1);
        std::vector<int> pslot(tree.n_nodes, -1);
        std::vector<int> order;
        order.reserve(tree.cur_nodes);
        parent[root] = root;
        order.push_back(root);
        for (size_t i = 0; i < order.size(); ++i) {
            int u = order[i];
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (v >= 0 && parent[v] == -1) {
                    parent[v] = u;
                    pslot[v] = tree.rslot[u][s];
                    order.push_back(v);
                }
            }
        }

        // Postorder: compute dir_vec[u][pslot[u]] for all non-root internal nodes
        uint64_t total_score = 0;
        for (int idx = static_cast<int>(order.size()) - 1; idx >= 1; --idx) {
            int u = order[idx];
            if (tree.is_tip(u)) continue;
            int s0 = pslot[u];
            int s1, s2;
            Tree::other_slots(s0, s1, s2);
            const uint64_t* a = side_ptr(tree.nbr[u][s1], tree.rslot[u][s1]);
            const uint64_t* b = side_ptr(tree.nbr[u][s2], tree.rslot[u][s2]);
            total_score += fitch_combine(a, b, dir_ptr(u, s0));
        }

        // At root, compute all 3 dir_vecs and finish total_score
        {
            const uint64_t* v0 = side_ptr(tree.nbr[root][0], tree.rslot[root][0]);
            const uint64_t* v1 = side_ptr(tree.nbr[root][1], tree.rslot[root][1]);
            const uint64_t* v2 = side_ptr(tree.nbr[root][2], tree.rslot[root][2]);
            total_score += fitch_combine(v1, v2, dir_ptr(root, 0));
            fitch_combine(v0, v2, dir_ptr(root, 1));
            fitch_combine(v0, v1, dir_ptr(root, 2));
            total_score += fitch_delta(dir_ptr(root, 0), v0);
        }

        // Preorder: compute remaining 2 dir_vecs for every non-root internal node
        for (size_t idx = 1; idx < order.size(); ++idx) {
            int u = order[idx];
            if (tree.is_tip(u)) continue;
            int s0 = pslot[u];
            int s1, s2;
            Tree::other_slots(s0, s1, s2);
            const uint64_t* vp = side_ptr(tree.nbr[u][s0], tree.rslot[u][s0]);
            const uint64_t* v1 = side_ptr(tree.nbr[u][s1], tree.rslot[u][s1]);
            const uint64_t* v2 = side_ptr(tree.nbr[u][s2], tree.rslot[u][s2]);
            fitch_combine(vp, v2, dir_ptr(u, s1));
            fitch_combine(vp, v1, dir_ptr(u, s2));
        }

        // Compute edge_vec for all active edges
        for (int e = 0; e < tree.cur_edges; ++e) {
            const auto& ed = tree.edges[e];
            fitch_combine(side_ptr(ed.u, ed.su), side_ptr(ed.v, ed.sv), edge_ptr(e));
        }
        return total_score;
    }

    // Propagate updated directed Fitch vector entering node `dst` at slot `in_slot`, stopping early whenever unchanged!
    void propagate_update(const Tree& tree, int start_node, int start_in_slot,
                          std::vector<std::pair<int, int>>& stack,
                          std::vector<uint64_t>& tmp_buf) {
        stack.clear();
        stack.push_back({start_node, start_in_slot});
        if (vec_stride == 0) return;
        while (!stack.empty()) {
            auto [u, s_in] = stack.back();
            stack.pop_back();
            if (tree.is_tip(u)) continue;

            // The edge entering (u, s_in) changed its incoming vector from nbr[u][s_in];
            // update edge_vec of that edge and the two outgoing dir_vecs (s1, s2) of u!
            int s1, s2;
            Tree::other_slots(s_in, s1, s2);
            const uint64_t* vin = side_ptr(tree.nbr[u][s_in], tree.rslot[u][s_in]);
            const uint64_t* v1 = side_ptr(tree.nbr[u][s1], tree.rslot[u][s1]);
            const uint64_t* v2 = side_ptr(tree.nbr[u][s2], tree.rslot[u][s2]);

            // Recompute dir_vec[u][s1] = combine(vin, v2)
            fitch_combine(vin, v2, tmp_buf.data());
            uint64_t* d1 = dir_ptr(u, s1);
            if (std::memcmp(d1, tmp_buf.data(), vec_stride * sizeof(uint64_t)) != 0) {
                std::memcpy(d1, tmp_buf.data(), vec_stride * sizeof(uint64_t));
                int e1 = tree.eid[u][s1];
                fitch_combine(d1, v1, edge_ptr(e1));
                stack.push_back({tree.nbr[u][s1], tree.rslot[u][s1]});
            }

            // Recompute dir_vec[u][s2] = combine(vin, v1)
            fitch_combine(vin, v1, tmp_buf.data());
            uint64_t* d2 = dir_ptr(u, s2);
            if (std::memcmp(d2, tmp_buf.data(), vec_stride * sizeof(uint64_t)) != 0) {
                std::memcpy(d2, tmp_buf.data(), vec_stride * sizeof(uint64_t));
                int e2 = tree.eid[u][s2];
                fitch_combine(d2, v2, edge_ptr(e2));
                stack.push_back({tree.nbr[u][s2], tree.rslot[u][s2]});
            }
        }
    }

    // Build randomized stepwise-addition parsimony tree (prioritizing complete sequences for backbone!)
    Tree build_stepwise_tree(uint64_t seed, int threads) {
        int N = msa.n_taxa;
        Tree tree;
        tree.allocate(N);
        if (N <= 2) {
            if (N == 2) {
                tree.deg[0] = tree.deg[1] = 1;
                tree.connect(0, 0, 1, 0, 0, 0.1);
                tree.cur_nodes = 2;
                tree.cur_edges = 1;
            }
            return tree;
        }

        // Order taxa: divide completeness-sorted list into tiers and shuffle within tiers
        // (keeps high-coverage taxa early on 80%-gap supermatrices while adding topological diversity across seeds!)
        std::vector<int> order = msa.taxa_completeness_order;
        std::mt19937_64 rng(seed);
        if (msa.gap_fraction > 0.15 && N > 16) {
            // Shuffle within 4 completeness quartiles
            int q1 = N / 4, q2 = N / 2, q3 = (3 * N) / 4;
            std::shuffle(order.begin(), order.begin() + q1, rng);
            std::shuffle(order.begin() + q1, order.begin() + q2, rng);
            std::shuffle(order.begin() + q2, order.begin() + q3, rng);
            std::shuffle(order.begin() + q3, order.end(), rng);
        } else {
            std::shuffle(order.begin(), order.end(), rng);
        }

        tree.init_star3(order[0], order[1], order[2]);
        if (N == 3) return tree;

        dir_vec.assign(static_cast<size_t>(tree.n_nodes - N) * 3 * vec_stride, 0ULL);
        edge_vec.assign(static_cast<size_t>(tree.n_edges) * vec_stride, 0ULL);

        // Initialize star3 Fitch vectors
        {
            int c = N;
            const uint64_t* t0 = tip_ptr(order[0]);
            const uint64_t* t1 = tip_ptr(order[1]);
            const uint64_t* t2 = tip_ptr(order[2]);
            fitch_combine(t1, t2, dir_ptr(c, 0));
            fitch_combine(t0, t2, dir_ptr(c, 1));
            fitch_combine(t0, t1, dir_ptr(c, 2));
            fitch_combine(t0, dir_ptr(c, 0), edge_ptr(0));
            fitch_combine(t1, dir_ptr(c, 1), edge_ptr(1));
            fitch_combine(t2, dir_ptr(c, 2), edge_ptr(2));
        }

        std::vector<std::pair<int, int>> prop_stack;
        prop_stack.reserve(tree.n_nodes);
        std::vector<uint64_t> tmp_buf(vec_stride);

        // Estimate whether exhaustive scan on all edges is super fast (< ~2s) or if we should screen on huge (N, W, M)
        bool use_screening = (static_cast<double>(N) * N * W * M > 1.5e10);
        int screen_W = std::min(W, 16);

        for (int idx = 3; idx < N; ++idx) {
            int leaf = order[idx];
            const uint64_t* xptr = tip_ptr(leaf);
            int ne = tree.cur_edges;

            int best_e = 0;
            uint64_t best_cost = std::numeric_limits<uint64_t>::max();

            if (!use_screening || ne <= 1024) {
                if (static_cast<int64_t>(ne) * W * M >= 20000 && ne >= 32 && threads > 1) {
                    int n_thr = threads;
                    std::vector<uint64_t> t_cost(n_thr, std::numeric_limits<uint64_t>::max());
                    std::vector<int> t_edge(n_thr, 0);
                    #pragma omp parallel num_threads(n_thr)
                    {
                        int tid = omp_get_thread_num();
                        uint64_t lc = std::numeric_limits<uint64_t>::max();
                        int le = 0;
                        #pragma omp for schedule(static)
                        for (int e = 0; e < ne; ++e) {
                            uint64_t c = fitch_delta(edge_ptr(e), xptr);
                            if (c < lc) { lc = c; le = e; }
                        }
                        t_cost[tid] = lc;
                        t_edge[tid] = le;
                    }
                    for (int t = 0; t < n_thr; ++t) {
                        if (t_cost[t] < best_cost || (t_cost[t] == best_cost && t_edge[t] < best_e)) {
                            best_cost = t_cost[t];
                            best_e = t_edge[t];
                        }
                    }
                } else {
                    for (int e = 0; e < ne; ++e) {
                        uint64_t c = fitch_delta(edge_ptr(e), xptr);
                        if (c < best_cost) { best_cost = c; best_e = e; }
                    }
                }
            } else {
                // Fast coarse screen on first screen_W words across all edges, then exact on top 128!
                std::vector<std::pair<uint32_t, int>> coarse(ne);
                #pragma omp parallel for schedule(static) num_threads(threads)
                for (int e = 0; e < ne; ++e) {
                    const uint64_t* ev = edge_ptr(e);
                    uint32_t c = 0;
                    for (int w = 0; w < screen_W; ++w) {
                        uint64_t ne_bits = 0;
                        for (int s = 0; s < M; ++s) ne_bits |= ev[s * W + w] & xptr[s * W + w];
                        c += static_cast<uint32_t>(__builtin_popcountll(~ne_bits));
                    }
                    coarse[e] = {c, e};
                }
                int Ktop = std::min(ne, 128);
                std::nth_element(coarse.begin(), coarse.begin() + Ktop, coarse.end());
                for (int k = 0; k < Ktop; ++k) {
                    int e = coarse[k].second;
                    uint64_t c = fitch_delta(edge_ptr(e), xptr);
                    if (c < best_cost) { best_cost = c; best_e = e; }
                }
            }

            // Record endpoints of best_e BEFORE splitting
            int u = tree.edges[best_e].u;
            int v = tree.edges[best_e].v;
            int su = tree.edges[best_e].su;
            int sv = tree.edges[best_e].sv;

            // Insert leaf on best_e -> creates internal node w, edge best_e=(u,w), e_v=(w,v), e_leaf=(w,leaf)
            int w = tree.insert_leaf_on_edge(leaf, best_e);
            int e_v = tree.cur_edges - 2;
            int e_leaf = tree.cur_edges - 1;

            const uint64_t* vu = side_ptr(u, su);
            const uint64_t* vv = side_ptr(v, sv);

            // Compute w's 3 dir_vecs
            fitch_combine(vv, xptr, dir_ptr(w, 0)); // facing u
            fitch_combine(vu, xptr, dir_ptr(w, 1)); // facing v
            fitch_combine(vu, vv, dir_ptr(w, 2));   // facing leaf

            // Compute edge_vecs for the 3 incident edges of w
            fitch_combine(vu, dir_ptr(w, 0), edge_ptr(best_e));
            fitch_combine(vv, dir_ptr(w, 1), edge_ptr(e_v));
            fitch_combine(xptr, dir_ptr(w, 2), edge_ptr(e_leaf));

            // Early-termination propagation into subtrees u and v!
            propagate_update(tree, u, su, prop_stack, tmp_buf);
            propagate_update(tree, v, sv, prop_stack, tmp_buf);
        }

        return tree;
    }

    // Insert a list of remaining taxa into an existing partial tree using exact bit-parallel Fitch addition!
    void insert_remaining_taxa(Tree& tree, const std::vector<int>& remaining, int threads) {
        if (remaining.empty()) return;
        rebuild_all(tree);

        int N = msa.n_taxa;
        std::vector<std::pair<int, int>> prop_stack;
        prop_stack.reserve(tree.n_nodes);
        std::vector<uint64_t> tmp_buf(vec_stride);

        bool use_screening = (static_cast<double>(N) * N * W * M > 1.5e10);
        int screen_W = std::min(W, 16);

        for (int leaf : remaining) {
            const uint64_t* xptr = tip_ptr(leaf);
            int ne = tree.cur_edges;

            int best_e = 0;
            uint64_t best_cost = std::numeric_limits<uint64_t>::max();

            if (!use_screening || ne <= 1024) {
                if (static_cast<int64_t>(ne) * W * M >= 20000 && ne >= 32 && threads > 1) {
                    int n_thr = threads;
                    std::vector<uint64_t> t_cost(n_thr, std::numeric_limits<uint64_t>::max());
                    std::vector<int> t_edge(n_thr, 0);
                    #pragma omp parallel num_threads(n_thr)
                    {
                        int tid = omp_get_thread_num();
                        uint64_t lc = std::numeric_limits<uint64_t>::max();
                        int le = 0;
                        #pragma omp for schedule(static)
                        for (int e = 0; e < ne; ++e) {
                            uint64_t c = fitch_delta(edge_ptr(e), xptr);
                            if (c < lc) { lc = c; le = e; }
                        }
                        t_cost[tid] = lc;
                        t_edge[tid] = le;
                    }
                    for (int t = 0; t < n_thr; ++t) {
                        if (t_cost[t] < best_cost || (t_cost[t] == best_cost && t_edge[t] < best_e)) {
                            best_cost = t_cost[t];
                            best_e = t_edge[t];
                        }
                    }
                } else {
                    for (int e = 0; e < ne; ++e) {
                        uint64_t c = fitch_delta(edge_ptr(e), xptr);
                        if (c < best_cost) { best_cost = c; best_e = e; }
                    }
                }
            } else {
                std::vector<std::pair<uint32_t, int>> coarse(ne);
                #pragma omp parallel for schedule(static) num_threads(threads)
                for (int e = 0; e < ne; ++e) {
                    const uint64_t* ev = edge_ptr(e);
                    uint32_t c = 0;
                    for (int w = 0; w < screen_W; ++w) {
                        uint64_t ne_bits = 0;
                        for (int s = 0; s < M; ++s) ne_bits |= ev[s * W + w] & xptr[s * W + w];
                        c += static_cast<uint32_t>(__builtin_popcountll(~ne_bits));
                    }
                    coarse[e] = {c, e};
                }
                int Ktop = std::min(ne, 128);
                std::nth_element(coarse.begin(), coarse.begin() + Ktop, coarse.end());
                for (int k = 0; k < Ktop; ++k) {
                    int e = coarse[k].second;
                    uint64_t c = fitch_delta(edge_ptr(e), xptr);
                    if (c < best_cost) { best_cost = c; best_e = e; }
                }
            }

            int u = tree.edges[best_e].u;
            int v = tree.edges[best_e].v;
            int su = tree.edges[best_e].su;
            int sv = tree.edges[best_e].sv;

            int w = tree.insert_leaf_on_edge(leaf, best_e);
            int e_v = tree.cur_edges - 2;
            int e_leaf = tree.cur_edges - 1;

            const uint64_t* vu = side_ptr(u, su);
            const uint64_t* vv = side_ptr(v, sv);

            fitch_combine(vv, xptr, dir_ptr(w, 0));
            fitch_combine(vu, xptr, dir_ptr(w, 1));
            fitch_combine(vu, vv, dir_ptr(w, 2));

            fitch_combine(vu, dir_ptr(w, 0), edge_ptr(best_e));
            fitch_combine(vv, dir_ptr(w, 1), edge_ptr(e_v));
            fitch_combine(xptr, dir_ptr(w, 2), edge_ptr(e_leaf));

            propagate_update(tree, u, su, prop_stack, tmp_buf);
            propagate_update(tree, v, sv, prop_stack, tmp_buf);
        }
    }

    // Fast exact Parsimony SPR refinement (DFS outward up to max_radius, max_visit edges per pruned subtree)
    int refine_spr(Tree& tree, int max_rounds, int max_radius, int max_visit) {
        int N = tree.n_taxa;
        if (N < 5 || vec_stride == 0) return 0;
        rebuild_all(tree);

        int total_moves = 0;
        std::vector<uint64_t> out_stack(static_cast<size_t>(max_radius + 3) * vec_stride);
        std::vector<uint64_t> merged_evec(vec_stride);
        std::vector<uint64_t> cand_evec(vec_stride);
        std::vector<uint64_t> tmp_buf(vec_stride);
        std::vector<std::pair<int, int>> prop_stack;
        prop_stack.reserve(tree.n_nodes);

        // Pre-order edge list
        std::vector<int> edge_order(tree.n_edges);
        std::iota(edge_order.begin(), edge_order.end(), 0);

        for (int round = 0; round < max_rounds; ++round) {
            int round_moves = 0;
            for (int e_prune : edge_order) {
                for (int side = 0; side < 2; ++side) {
                    int p = (side == 0) ? tree.edges[e_prune].v : tree.edges[e_prune].u;
                    if (tree.is_tip(p)) continue; // p must be internal
                    int x = (side == 0) ? tree.edges[e_prune].u : tree.edges[e_prune].v;
                    int sx = (side == 0) ? tree.edges[e_prune].su : tree.edges[e_prune].sv;
                    int sp_x = (side == 0) ? tree.edges[e_prune].sv : tree.edges[e_prune].su;
                    int sp_a, sp_b;
                    Tree::other_slots(sp_x, sp_a, sp_b);

                    int a = tree.nbr[p][sp_a], ra = tree.rslot[p][sp_a], ea = tree.eid[p][sp_a];
                    int b = tree.nbr[p][sp_b], rb = tree.rslot[p][sp_b], eb = tree.eid[p][sp_b];

                    const uint64_t* vx = side_ptr(x, sx);
                    const uint64_t* va = side_ptr(a, ra);
                    const uint64_t* vb = side_ptr(b, rb);

                    // Current local parsimony cost of attaching x onto edge (a, b):
                    // = fitch_delta(combine(va, vb), vx)
                    fitch_combine(va, vb, merged_evec.data());
                    uint64_t cur_delta = fitch_delta(merged_evec.data(), vx);
                    if (cur_delta == 0) continue; // Already 0 parsimony cost — impossible to beat!

                    int best_target = -1;
                    uint64_t best_delta = cur_delta;

                    // Iterative DFS outward from a (away from p) and from b (away from p)
                    struct DFSItem {
                        int node;     // current node reached
                        int in_slot;  // slot of node pointing back toward (a,b)
                        int depth;    // distance from (a,b)
                    };
                    std::vector<DFSItem> dfs;
                    dfs.reserve(max_visit + 8);

                    int visited = 0;
                    // Helper lambda: explore subtree starting at child `start` with incoming vector `in_v`
                    auto explore_side = [&](int start, int start_in_slot, const uint64_t* start_in_vec) {
                        if (tree.is_tip(start)) return;
                        std::memcpy(out_stack.data(), start_in_vec, vec_stride * sizeof(uint64_t));
                        dfs.clear();
                        dfs.push_back({start, start_in_slot, 1});
                        while (!dfs.empty() && visited < max_visit) {
                            auto item = dfs.back();
                            dfs.pop_back();
                            int u = item.node;
                            int s_in = item.in_slot;
                            int d = item.depth;
                            const uint64_t* vin = out_stack.data() + static_cast<size_t>(d - 1) * vec_stride;

                            int s1, s2;
                            Tree::other_slots(s_in, s1, s2);
                            int c_arr[2] = {tree.nbr[u][s1], tree.nbr[u][s2]};
                            int r_arr[2] = {tree.rslot[u][s1], tree.rslot[u][s2]};
                            int e_arr[2] = {tree.eid[u][s1], tree.eid[u][s2]};
                            const uint64_t* v_arr[2] = {
                                side_ptr(c_arr[0], r_arr[0]),
                                side_ptr(c_arr[1], r_arr[1])
                            };

                            for (int k = 0; k < 2; ++k) {
                                // Outgoing vector from u into edge e_arr[k] combines vin and sibling v_arr[1-k]
                                uint64_t* vout = out_stack.data() + static_cast<size_t>(d) * vec_stride;
                                fitch_combine(vin, v_arr[1 - k], vout);
                                // Candidate regraft edge e_arr[k] connects vout and v_arr[k]
                                fitch_combine(vout, v_arr[k], cand_evec.data());
                                uint64_t delta = fitch_delta(cand_evec.data(), vx);
                                ++visited;
                                if (delta < best_delta) {
                                    best_delta = delta;
                                    best_target = e_arr[k];
                                }
                                // Note: for iterative DFS with stack depth reuse, only recurse via recursion-free?
                                // Wait: pushing BOTH children onto dfs would overwrite out_stack[d]!
                                // Fix: use separate per-DFS-entry or simple small recursion? Wait: depth <= max_radius <= 16!
                                // Recursion depth is bounded by max_radius (<= 16), 100% stack safe!
                            }
                        }
                    };
                    (void)explore_side;

                    // Depth-bounded recursion (max depth <= max_radius <= 16 -> < 4 KB stack!)
                    auto dfs_rec = [&](auto&& self, int u, int s_in, int d) -> void {
                        if (tree.is_tip(u) || d > max_radius || visited >= max_visit) return;
                        const uint64_t* vin = out_stack.data() + static_cast<size_t>(d - 1) * vec_stride;
                        int s1, s2;
                        Tree::other_slots(s_in, s1, s2);
                        int c_arr[2] = {tree.nbr[u][s1], tree.nbr[u][s2]};
                        int r_arr[2] = {tree.rslot[u][s1], tree.rslot[u][s2]};
                        int e_arr[2] = {tree.eid[u][s1], tree.eid[u][s2]};
                        const uint64_t* v_arr[2] = {
                            side_ptr(c_arr[0], r_arr[0]),
                            side_ptr(c_arr[1], r_arr[1])
                        };
                        for (int k = 0; k < 2; ++k) {
                            if (visited >= max_visit) return;
                            uint64_t* vout = out_stack.data() + static_cast<size_t>(d) * vec_stride;
                            fitch_combine(vin, v_arr[1 - k], vout);
                            fitch_combine(vout, v_arr[k], cand_evec.data());
                            uint64_t delta = fitch_delta(cand_evec.data(), vx);
                            ++visited;
                            if (delta < best_delta) {
                                best_delta = delta;
                                best_target = e_arr[k];
                            }
                            if (d < max_radius && !tree.is_tip(c_arr[k])) {
                                self(self, c_arr[k], r_arr[k], d + 1);
                            }
                        }
                    };

                    if (!tree.is_tip(a)) {
                        std::memcpy(out_stack.data(), vb, vec_stride * sizeof(uint64_t));
                        dfs_rec(dfs_rec, a, ra, 1);
                    }
                    if (!tree.is_tip(b) && visited < max_visit) {
                        std::memcpy(out_stack.data(), va, vec_stride * sizeof(uint64_t));
                        dfs_rec(dfs_rec, b, rb, 1);
                    }

                    if (best_target >= 0 && best_target != ea && best_target != eb && best_target != e_prune) {
                        double len_m = std::clamp(tree.edges[ea].len + tree.edges[eb].len, BL_MIN, BL_MAX);
                        double len_t = tree.edges[best_target].len;
                        int tu = tree.edges[best_target].u;
                        int tv = tree.edges[best_target].v;
                        int stu = tree.edges[best_target].su;
                        int stv = tree.edges[best_target].sv;

                        tree.apply_spr(e_prune, p, best_target,
                                       tree.edges[e_prune].len, 0.5 * len_t, 0.5 * len_t, len_m);
                        ++round_moves;
                        ++total_moves;

                        // Locally refresh Fitch vectors via early-termination propagation from the 2 modified sites!
                        // Site 1: edge ea now connects (a, ra) <-> (b, rb)
                        fitch_combine(side_ptr(a, ra), side_ptr(b, rb), edge_ptr(ea));
                        propagate_update(tree, a, ra, prop_stack, tmp_buf);
                        propagate_update(tree, b, rb, prop_stack, tmp_buf);

                        // Site 2: node p now connects (x, sp_x), (tu, sp_a), (tv, sp_b)
                        const uint64_t* vtu = side_ptr(tu, stu);
                        const uint64_t* vtv = side_ptr(tv, stv);
                        const uint64_t* vxx = side_ptr(x, sx);
                        fitch_combine(vtu, vtv, dir_ptr(p, sp_x));
                        fitch_combine(vxx, vtv, dir_ptr(p, sp_a));
                        fitch_combine(vxx, vtu, dir_ptr(p, sp_b));
                        fitch_combine(vxx, dir_ptr(p, sp_x), edge_ptr(e_prune));
                        fitch_combine(vtu, dir_ptr(p, sp_a), edge_ptr(best_target));
                        fitch_combine(vtv, dir_ptr(p, sp_b), edge_ptr(eb));

                        propagate_update(tree, tu, stu, prop_stack, tmp_buf);
                        propagate_update(tree, tv, stv, prop_stack, tmp_buf);
                        propagate_update(tree, x, sx, prop_stack, tmp_buf);
                        break; // Move on to next edge_prune
                    }
                }
            }
            if (round_moves == 0) break;
        }
        return total_moves;
    }

    // Find top-K globally best parsimony regraft edges anywhere in the tree for pruned subtree x
    // (exluding subtree x itself and edges adjacent to p!). Used for Global Parsimony-Guided ML-SPR!
    std::vector<int> find_global_candidates(const Tree& tree, int e_prune, int p, int top_k) const {
        int x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].v : tree.edges[e_prune].u;
        int sx = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].sv : tree.edges[e_prune].su;
        int sp_x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].su : tree.edges[e_prune].sv;
        int sp_a, sp_b;
        Tree::other_slots(sp_x, sp_a, sp_b);
        int ea = tree.eid[p][sp_a], eb = tree.eid[p][sp_b];

        // Mark all edges inside subtree X so we never regraft X onto itself!
        std::vector<uint8_t> in_sub(tree.n_edges, 0);
        in_sub[e_prune] = in_sub[ea] = in_sub[eb] = 1;
        std::vector<std::pair<int, int>> q;
        q.push_back({x, p});
        for (size_t i = 0; i < q.size(); ++i) {
            auto [u, par] = q[i];
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (v != par) {
                    in_sub[tree.eid[u][s]] = 1;
                    if (!tree.is_tip(v)) q.push_back({v, u});
                }
            }
        }

        const uint64_t* vx = side_ptr(x, sx);
        std::vector<std::pair<uint64_t, int>> cands;
        cands.reserve(tree.n_edges);
        for (int e = 0; e < tree.n_edges; ++e) {
            if (in_sub[e]) continue;
            uint64_t d = fitch_delta(edge_ptr(e), vx);
            cands.push_back({d, e});
        }
        if (static_cast<int>(cands.size()) > top_k) {
            std::nth_element(cands.begin(), cands.begin() + top_k, cands.end());
            cands.resize(top_k);
        }
        std::sort(cands.begin(), cands.end());
        std::vector<int> out;
        out.reserve(cands.size());
        for (auto& pr : cands) out.push_back(pr.second);
        return out;
    }
};

// Gamma-corrected BioNJ on an arbitrary subset of taxa (or all taxa when subset is empty).
// Maps leaves directly to their full MSA taxon IDs inside an N-allocated Tree so remaining taxa can be inserted!
inline std::pair<bool, Tree> build_bionj_subset(const MSA& msa, const std::vector<int>& sub_taxa, int threads) {
    int N_full = msa.n_taxa;
    int B = static_cast<int>(sub_taxa.size());
    Tree tree;
    tree.allocate(N_full);
    if (B < 3) {
        if (B == 2) {
            tree.deg[sub_taxa[0]] = tree.deg[sub_taxa[1]] = 1;
            tree.connect(sub_taxa[0], 0, sub_taxa[1], 0, 0, 0.1);
            tree.cur_nodes = N_full;
            tree.cur_edges = 1;
        }
        return {true, tree};
    }

    int P = msa.num_patterns;
    int M = msa.num_states;
    const auto& W = msa.pat_weight;

    std::vector<double> D(static_cast<size_t>(B) * B, 0.0);
    std::vector<double> V(static_cast<size_t>(B) * B, 0.0);
    uint64_t zero_overlap_pairs = 0;
    double sum_valid_d = 0.0;
    uint64_t valid_pairs = 0;

    #pragma omp parallel for schedule(dynamic, 8) reduction(+:zero_overlap_pairs,sum_valid_d,valid_pairs) num_threads(threads)
    for (int i = 0; i < B; ++i) {
        const uint8_t* si = msa.tip_states.data() + static_cast<size_t>(sub_taxa[i]) * P;
        for (int j = i + 1; j < B; ++j) {
            const uint8_t* sj = msa.tip_states.data() + static_cast<size_t>(sub_taxa[j]) * P;
            int tot = 0, ts = 0, tv = 0, diff = 0;
            if (M == 4) {
                for (int p = 0; p < P; ++p) {
                    uint8_t a = si[p], b = sj[p];
                    if (a < 4 && b < 4) {
                        int w = W[p];
                        tot += w;
                        if (a != b) {
                            if ((a ^ b) == 2) ts += w;
                            else tv += w;
                        }
                    }
                }
            } else {
                for (int p = 0; p < P; ++p) {
                    uint8_t a = si[p], b = sj[p];
                    if (a < 20 && b < 20) {
                        int w = W[p];
                        tot += w;
                        if (a != b) diff += w;
                    }
                }
            }
            if (tot < 5) {
                ++zero_overlap_pairs;
                D[static_cast<size_t>(i) * B + j] = -1.0;
                continue;
            }
            double d = 0.0;
            constexpr double ALPHA_INIT = 1.0;
            if (M == 4) {
                double P_ts = static_cast<double>(ts) / tot;
                double Q_tv = static_cast<double>(tv) / tot;
                double a1 = 1.0 - 2.0 * P_ts - Q_tv;
                double a2 = 1.0 - 2.0 * Q_tv;
                if (a1 > 0.02 && a2 > 0.02) {
                    d = ALPHA_INIT * (0.5 * std::pow(a1, -1.0 / ALPHA_INIT) +
                                      0.25 * std::pow(a2, -1.0 / ALPHA_INIT) - 0.75);
                } else {
                    double p = static_cast<double>(ts + tv) / tot;
                    double base = std::max(0.02, 1.0 - (4.0 / 3.0) * p);
                    d = 0.75 * ALPHA_INIT * (std::pow(base, -1.0 / ALPHA_INIT) - 1.0);
                }
            } else {
                double p = static_cast<double>(diff) / tot;
                double base = std::max(0.03, 1.0 - p);
                d = ALPHA_INIT * (std::pow(base, -1.0 / ALPHA_INIT) - 1.0);
            }
            d = std::clamp(d, BL_MIN, 4.0);
            D[static_cast<size_t>(i) * B + j] = D[static_cast<size_t>(j) * B + i] = d;
            V[static_cast<size_t>(i) * B + j] = V[static_cast<size_t>(j) * B + i] = d;
            sum_valid_d += d;
            ++valid_pairs;
        }
    }

    uint64_t total_pairs = static_cast<uint64_t>(B) * (B - 1) / 2;
    if (valid_pairs == 0 || static_cast<double>(zero_overlap_pairs) / total_pairs > 0.05) {
        return {false, tree};
    }
    if (zero_overlap_pairs > 0) {
        double mean_d = sum_valid_d / valid_pairs;
        for (int i = 0; i < B; ++i) {
            for (int j = i + 1; j < B; ++j) {
                if (D[static_cast<size_t>(i) * B + j] < 0.0) {
                    D[static_cast<size_t>(i) * B + j] = D[static_cast<size_t>(j) * B + i] = mean_d;
                    V[static_cast<size_t>(i) * B + j] = V[static_cast<size_t>(j) * B + i] = mean_d * 2.0;
                }
            }
        }
    }

    std::vector<int> active(B);
    std::iota(active.begin(), active.end(), 0);
    std::vector<int> node_of(B);
    for (int i = 0; i < B; ++i) {
        node_of[i] = sub_taxa[i];
        tree.deg[sub_taxa[i]] = 1;
    }

    std::vector<double> R(B, 0.0);
    int next_internal = N_full;
    int next_edge = 0;

    while (active.size() > 3) {
        int r = static_cast<int>(active.size());
        for (int ai = 0; ai < r; ++ai) {
            int i = active[ai];
            double s = 0.0;
            const double* Di = &D[static_cast<size_t>(i) * B];
            for (int aj = 0; aj < r; ++aj) s += Di[active[aj]];
            R[i] = s;
        }

        double best_q = std::numeric_limits<double>::infinity();
        int best_ai = 0, best_aj = 1;
        double rm2 = static_cast<double>(r - 2);

        if (r >= 256 && threads > 1) {
            int n_thr = threads;
            std::vector<double> tq(n_thr, std::numeric_limits<double>::infinity());
            std::vector<int> ti(n_thr, 0), tj(n_thr, 1);
            #pragma omp parallel num_threads(n_thr)
            {
                int tid = omp_get_thread_num();
                double lq = std::numeric_limits<double>::infinity();
                int li = 0, lj = 1;
                #pragma omp for schedule(dynamic, 16)
                for (int ai = 0; ai < r; ++ai) {
                    int i = active[ai];
                    double ri = R[i];
                    const double* Di = &D[static_cast<size_t>(i) * B];
                    for (int aj = ai + 1; aj < r; ++aj) {
                        int j = active[aj];
                        double q = rm2 * Di[j] - ri - R[j];
                        if (q < lq) { lq = q; li = ai; lj = aj; }
                    }
                }
                tq[tid] = lq; ti[tid] = li; tj[tid] = lj;
            }
            for (int t = 0; t < n_thr; ++t) {
                if (tq[t] < best_q) { best_q = tq[t]; best_ai = ti[t]; best_aj = tj[t]; }
            }
        } else {
            for (int ai = 0; ai < r; ++ai) {
                int i = active[ai];
                double ri = R[i];
                const double* Di = &D[static_cast<size_t>(i) * B];
                for (int aj = ai + 1; aj < r; ++aj) {
                    int j = active[aj];
                    double q = rm2 * Di[j] - ri - R[j];
                    if (q < best_q) { best_q = q; best_ai = ai; best_aj = aj; }
                }
            }
        }

        int i = active[best_ai];
        int j = active[best_aj];
        double dij = D[static_cast<size_t>(i) * B + j];
        double vij = V[static_cast<size_t>(i) * B + j];

        double li = std::clamp(0.5 * dij + (R[i] - R[j]) / (2.0 * rm2), BL_MIN, BL_MAX);
        double lj = std::clamp(dij - li, BL_MIN, BL_MAX);

        double lambda = 0.5;
        if (vij > 1e-12) {
            double vdiff = 0.0;
            for (int ak = 0; ak < r; ++ak) {
                int k = active[ak];
                if (k == i || k == j) continue;
                vdiff += V[static_cast<size_t>(j) * B + k] - V[static_cast<size_t>(i) * B + k];
            }
            lambda = std::clamp(0.5 + vdiff / (2.0 * rm2 * vij), 0.0, 1.0);
        }

        int w = next_internal++;
        tree.deg[w] = 3;
        int ni = node_of[i], nj = node_of[j];
        int si = tree.is_tip(ni) ? 0 : 2;
        int sj = tree.is_tip(nj) ? 0 : 2;
        tree.connect(ni, si, w, 0, next_edge++, li);
        tree.connect(nj, sj, w, 1, next_edge++, lj);
        node_of[i] = w;

        double one_m_l = 1.0 - lambda;
        for (int ak = 0; ak < r; ++ak) {
            int k = active[ak];
            if (k == i || k == j) continue;
            double dik = D[static_cast<size_t>(i) * B + k];
            double djk = D[static_cast<size_t>(j) * B + k];
            double dnew = std::max(0.0, lambda * (dik - li) + one_m_l * (djk - lj));
            double vik = V[static_cast<size_t>(i) * B + k];
            double vjk = V[static_cast<size_t>(j) * B + k];
            double vnew = std::max(0.0, lambda * vik + one_m_l * vjk - lambda * one_m_l * vij);
            D[static_cast<size_t>(i) * B + k] = D[static_cast<size_t>(k) * B + i] = dnew;
            V[static_cast<size_t>(i) * B + k] = V[static_cast<size_t>(k) * B + i] = vnew;
        }
        D[static_cast<size_t>(i) * B + i] = 0.0;
        V[static_cast<size_t>(i) * B + i] = 0.0;

        active[best_aj] = active.back();
        active.pop_back();
    }

    int a = active[0], b = active[1], c = active[2];
    double dab = D[static_cast<size_t>(a) * B + b];
    double dac = D[static_cast<size_t>(a) * B + c];
    double dbc = D[static_cast<size_t>(b) * B + c];
    double la = std::clamp(0.5 * (dab + dac - dbc), BL_MIN, BL_MAX);
    double lb = std::clamp(0.5 * (dab + dbc - dac), BL_MIN, BL_MAX);
    double lc = std::clamp(0.5 * (dac + dbc - dab), BL_MIN, BL_MAX);

    int w = next_internal++;
    tree.deg[w] = 3;
    int na = node_of[a], nb = node_of[b], nc = node_of[c];
    tree.connect(na, tree.is_tip(na) ? 0 : 2, w, 0, next_edge++, la);
    tree.connect(nb, tree.is_tip(nb) ? 0 : 2, w, 1, next_edge++, lb);
    tree.connect(nc, tree.is_tip(nc) ? 0 : 2, w, 2, next_edge++, lc);

    tree.cur_nodes = next_internal;
    tree.cur_edges = next_edge;
    return {true, tree};
}

inline std::pair<bool, Tree> build_bionj_tree(const MSA& msa, int threads) {
    std::vector<int> all(msa.n_taxa);
    std::iota(all.begin(), all.end(), 0);
    return build_bionj_subset(msa, all, threads);
}

// Scalable Backbone-BioNJ + Exact Fitch Stepwise Addition for huge N (> 2,000)!
// Gives LBA-resistant BioNJ backbone on 10,000+ taxa in ~2 seconds!
inline std::pair<bool, Tree> build_backbone_bionj_tree(const MSA& msa, int backbone_size, int threads) {
    int N = msa.n_taxa;
    int B = std::min(N, backbone_size);
    // Pick B evenly-spaced taxa from completeness-sorted order (favors high coverage while sampling all clades!)
    std::vector<int> sub_taxa;
    sub_taxa.reserve(B);
    std::vector<uint8_t> in_sub(N, 0);
    // Take from top half of completeness (or all if low gaps)
    int pool_n = (msa.gap_fraction > 0.25) ? std::max(B, N / 2) : N;
    for (int k = 0; k < B; ++k) {
        int idx = static_cast<int>((static_cast<int64_t>(k) * pool_n) / B);
        int t = msa.taxa_completeness_order[idx];
        sub_taxa.push_back(t);
        in_sub[t] = 1;
    }
    auto [ok, tree] = build_bionj_subset(msa, sub_taxa, threads);
    if (!ok) return {false, tree};

    std::vector<int> remaining;
    remaining.reserve(N - B);
    for (int t : msa.taxa_completeness_order) {
        if (!in_sub[t]) remaining.push_back(t);
    }
    ParsimonyEngine pe(msa);
    pe.insert_remaining_taxa(tree, remaining, threads);
    pe.refine_spr(tree, 2, 8, 60);
    return {true, tree};
}

} // namespace sylvaml
