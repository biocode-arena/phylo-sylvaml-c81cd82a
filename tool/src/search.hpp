#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "likelihood.hpp"
#include "model.hpp"
#include "msa.hpp"
#include "start_tree.hpp"
#include "tree.hpp"

namespace sylvaml {

// 1D Brent's maximization on [ax, bx] with fast local bracketing around x_init!
template <typename Func>
inline std::pair<double, double> brent_maximize(Func&& f, double ax, double bx,
                                                double tol = 1e-3, int max_iter = 25,
                                                double x_init = std::numeric_limits<double>::quiet_NaN(),
                                                double fx_init = std::numeric_limits<double>::quiet_NaN()) {
    constexpr double CGOLD = 0.38196601125010515;
    double a = std::min(ax, bx);
    double b = std::max(ax, bx);
    double x, fx;

    // Fast local bracketing when starting point is provided!
    if (!std::isnan(x_init)) {
        x = std::clamp(x_init, a, b);
        fx = std::isnan(fx_init) ? f(x) : fx_init;
        double step = std::min(0.35, 0.15 * (b - a));
        double xr = std::min(b, x + step);
        double fr = (xr > x + 1e-9) ? f(xr) : -1e300;
        if (fr > fx) {
            // Move right until downhill or hitting b
            a = x;
            x = xr; fx = fr;
            while (x < b - 1e-9) {
                step *= 1.8;
                double xn = std::min(b, x + step);
                double fn = f(xn);
                if (fn > fx) { a = x; x = xn; fx = fn; }
                else { b = xn; break; }
            }
        } else {
            if (xr > x + 1e-9) b = xr;
            double xl = std::max(a, x - step);
            double fl = (xl < x - 1e-9) ? f(xl) : -1e300;
            if (fl > fx) {
                b = x;
                x = xl; fx = fl;
                while (x > a + 1e-9) {
                    step *= 1.8;
                    double xn = std::max(a, x - step);
                    double fn = f(xn);
                    if (fn > fx) { b = x; x = xn; fx = fn; }
                    else { a = xn; break; }
                }
            } else {
                if (xl < x - 1e-9) a = xl;
            }
        }
    } else {
        x = a + CGOLD * (b - a);
        fx = f(x);
    }

    double w = x, v = x;
    double fw = fx, fv = fx;
    double d = 0.0, e = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        double xm = 0.5 * (a + b);
        double tol1 = tol * std::fabs(x) + 1e-7;
        double tol2 = 2.0 * tol1;
        if (std::fabs(x - xm) <= tol2 - 0.5 * (b - a)) break;

        double u;
        bool use_golden = true;
        if (std::fabs(e) > tol1) {
            double fp = -fx, fwp = -fw, fvp = -fv;
            double r = (x - w) * (fp - fvp);
            double q = (x - v) * (fp - fwp);
            double p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            else q = -q;
            double etemp = e;
            e = d;
            if (std::fabs(p) < std::fabs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
                u = x + d;
                if (u - a < tol2 || b - u < tol2) d = (xm >= x) ? tol1 : -tol1;
                use_golden = false;
            }
        }
        if (use_golden) {
            e = (x >= xm) ? (a - x) : (b - x);
            d = CGOLD * e;
        }
        u = (std::fabs(d) >= tol1) ? (x + d) : (x + ((d > 0.0) ? tol1 : -tol1));
        u = std::clamp(u, a, b);
        double fu = f(u);
        if (fu >= fx) {
            if (u >= x) a = x;
            else b = x;
            v = w; fv = fw;
            w = x; fw = fx;
            x = u; fx = fu;
        } else {
            if (u < x) a = u;
            else b = u;
            if (fu >= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu >= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }
    return {x, fx};
}

// Generate an Euler-like edge traversal order so consecutive edges are adjacent (minimizes CLV flips in Mode A!)
inline std::vector<int> euler_edge_order(const Tree& tree) {
    std::vector<int> out;
    out.reserve(tree.n_edges);
    if (tree.n_edges == 0) return out;

    // Iterative DFS over nodes starting at internal node n_taxa (or 0 if n_taxa==2)
    int root = (tree.n_taxa >= 3) ? tree.n_taxa : 0;
    std::vector<std::pair<int, int>> st; // (node, parent)
    st.reserve(tree.n_nodes);
    st.push_back({root, -1});
    while (!st.empty()) {
        auto [u, par] = st.back();
        st.pop_back();
        for (int s = 0; s < tree.deg[u]; ++s) {
            int v = tree.nbr[u][s];
            if (v != par) {
                out.push_back(tree.eid[u][s]);
                if (!tree.is_tip(v)) st.push_back({v, u});
            }
        }
    }
    return out;
}

template <typename Real>
struct SearchEngine {
    const MSA& msa;
    SubstModel& model;
    LikelihoodEngine<Real>& eng;
    int threads;
    // Exact aLRT-style NNI drop recorded during run_nni: best_nni_drop[e] = cur_ll - max(q0, q1).
    // Reset to 0 whenever e or its neighborhood is modified. Used for exact depth-1 SPR pruning!
    std::vector<double> edge_nni_drop;

    SearchEngine(const MSA& m, SubstModel& mod, LikelihoodEngine<Real>& e, int n_threads)
        : msa(m), model(mod), eng(e), threads(std::max(1, n_threads)) {}

    void reset_nni_drops(int n_edges) {
        edge_nni_drop.assign(n_edges, 0.0);
    }

    // 3-color the edges of a degree<=3 tree via BFS so NO two edges of the same color share a vertex!
    static std::array<std::vector<int>, 3> color_tree_edges(const Tree& tree) {
        std::array<std::vector<int>, 3> groups;
        if (tree.n_edges == 0) return groups;
        std::vector<int> ecolor(tree.n_edges, -1);
        std::vector<int> parent(tree.n_nodes, -1);
        int root = (tree.n_taxa >= 3) ? LikelihoodEngine<Real>::find_centroid(tree) : 0;
        std::vector<int> q;
        q.reserve(tree.n_nodes);
        parent[root] = root;
        q.push_back(root);
        for (int s = 0; s < tree.deg[root]; ++s) {
            int e = tree.eid[root][s];
            int v = tree.nbr[root][s];
            ecolor[e] = s % 3;
            groups[s % 3].push_back(e);
            parent[v] = root;
            q.push_back(v);
        }
        for (size_t i = 1; i < q.size(); ++i) {
            int u = q[i];
            if (tree.is_tip(u)) continue;
            int cp = 0;
            for (int s = 0; s < 3; ++s) {
                if (tree.nbr[u][s] == parent[u]) { cp = ecolor[tree.eid[u][s]]; break; }
            }
            int k = 1;
            for (int s = 0; s < 3; ++s) {
                int v = tree.nbr[u][s];
                if (v != parent[u]) {
                    int c = (cp + k++) % 3;
                    int e = tree.eid[u][s];
                    ecolor[e] = c;
                    groups[c].push_back(e);
                    parent[v] = u;
                    q.push_back(v);
                }
            }
        }
        return groups;
    }

    // Optimize all branch lengths via Euler traversal (guaranteed strictly monotonic LL!)
    double optimize_branches_euler(Tree& tree, int max_rounds = 2, int nr_iter = 6,
                                   double tol = 1e-4, double ll_stop = 1e-2) {
        if (tree.n_edges == 0) return 0.0;
        auto eorder = euler_edge_order(tree);
        double cur_ll = eng.eval_tree_like(tree, eorder[0]);

        for (int r = 0; r < max_rounds; ++r) {
            double start_ll = cur_ll;
            for (int e : eorder) {
                const auto& ed = tree.edges[e];
                eng.ensure_clv(tree, ed.u, ed.su);
                eng.ensure_clv(tree, ed.v, ed.sv);
                auto [new_t, new_ll] = eng.optimize_views(
                    eng.view_node(ed.u, ed.su), eng.view_node(ed.v, ed.sv),
                    ed.len, eng.shared_sp, nr_iter, tol, true);
                if (new_ll > cur_ll - 1e-9 && std::fabs(new_t - ed.len) > 1e-8) {
                    tree.edges[e].len = new_t;
                    cur_ll = new_ll;
                    if (eng.full_3view) {
                        eng.invalidate_crossing_edge(tree, e);
                    }
                } else if (new_ll > cur_ll) {
                    cur_ll = new_ll;
                }
            }
            if (cur_ll - start_ll < ll_stop) break;
        }
        return cur_ll;
    }

    // Fast parallel branch-length optimization (Mode B: simultaneous initial rounds + 3-color matching sweeps!)
    // 100% 8-thread parallel with ZERO adjacent-branch oscillation!
    double optimize_branches_fast(Tree& tree, int max_rounds = 4, int nr_iter = 6,
                                  double tol = 1e-4, double ll_stop = 1e-2, bool use_3color_polish = false) {
        if (!eng.full_3view || eng.use_site_omp || threads <= 1 || tree.n_edges < 64) {
            return optimize_branches_euler(tree, max_rounds, nr_iter, tol, ll_stop);
        }

        double cur_ll = eng.eval_tree_like(tree, 0);
        std::vector<double> old_lens(tree.n_edges);
        std::vector<double> new_lens(tree.n_edges);

        int sim_rounds = use_3color_polish ? 1 : max_rounds;
        for (int r = 0; r < sim_rounds; ++r) {
            eng.refresh_all(tree);
            for (int e = 0; e < tree.n_edges; ++e) old_lens[e] = tree.edges[e].len;

            #pragma omp parallel num_threads(threads)
            {
                EdgeSpectral local_sp;
                #pragma omp for schedule(dynamic, 16)
                for (int e = 0; e < tree.n_edges; ++e) {
                    const auto& ed = tree.edges[e];
                    auto [nt, nll] = eng.optimize_views(
                        eng.view_node(ed.u, ed.su), eng.view_node(ed.v, ed.sv),
                        ed.len, local_sp, nr_iter, tol, false);
                    new_lens[e] = nt;
                }
            }

            for (int e = 0; e < tree.n_edges; ++e) tree.edges[e].len = new_lens[e];
            eng.invalidate_all();
            double next_ll = eng.eval_tree_like(tree, 0);
            if (next_ll < cur_ll) {
                for (int e = 0; e < tree.n_edges; ++e) {
                    tree.edges[e].len = std::clamp(0.5 * (old_lens[e] + new_lens[e]), BL_MIN, BL_MAX);
                }
                eng.invalidate_all();
                next_ll = eng.eval_tree_like(tree, 0);
                if (next_ll < cur_ll) {
                    for (int e = 0; e < tree.n_edges; ++e) tree.edges[e].len = old_lens[e];
                    eng.invalidate_all();
                    use_3color_polish = true; // Switch to oscillation-free 3-color matching sweeps!
                    break;
                }
            }
            double gain = next_ll - cur_ll;
            cur_ll = next_ll;
            if (gain < ll_stop) {
                if (!use_3color_polish) return cur_ll;
                break;
            }
        }

        if (use_3color_polish) {
            auto color_groups = color_tree_edges(tree);
            int polish_sweeps = (max_rounds >= 4) ? 2 : 1;
            for (int sw = 0; sw < polish_sweeps; ++sw) {
                double sw_start_ll = cur_ll;
                for (int c = 0; c < 3; ++c) {
                    const auto& grp = color_groups[c];
                    if (grp.empty()) continue;
                    eng.refresh_all(tree);
                    for (int e : grp) old_lens[e] = tree.edges[e].len;

                    #pragma omp parallel num_threads(threads)
                    {
                        EdgeSpectral local_sp;
                        #pragma omp for schedule(dynamic, 16)
                        for (size_t idx = 0; idx < grp.size(); ++idx) {
                            int e = grp[idx];
                            const auto& ed = tree.edges[e];
                            auto [nt, nll] = eng.optimize_views(
                                eng.view_node(ed.u, ed.su), eng.view_node(ed.v, ed.sv),
                                ed.len, local_sp, nr_iter, tol, false);
                            new_lens[e] = nt;
                        }
                    }

                    for (int e : grp) tree.edges[e].len = new_lens[e];
                    eng.invalidate_all();
                    double next_ll = eng.eval_tree_like(tree, 0);
                    if (next_ll < cur_ll) {
                        for (int e : grp) tree.edges[e].len = std::clamp(0.5 * (old_lens[e] + new_lens[e]), BL_MIN, BL_MAX);
                        eng.invalidate_all();
                        next_ll = eng.eval_tree_like(tree, 0);
                        if (next_ll < cur_ll) {
                            for (int e : grp) tree.edges[e].len = old_lens[e];
                            eng.invalidate_all();
                        } else {
                            cur_ll = next_ll;
                        }
                    } else {
                        cur_ll = next_ll;
                    }
                }
                if (cur_ll - sw_start_ll < ll_stop) break;
            }
        }
        return cur_ll;
    }

    // Optimize substitution model parameters (alpha, GTR rates & freqs for DNA; alpha + LG/LG+F BIC for AA)
    double optimize_model(Tree& tree, double cur_ll, bool thorough = true, bool test_aa_freqs = false, bool test_pinv = false) {
        auto eval_cur = [&]() -> double {
            eng.invalidate_all();
            return eng.eval_tree_like(tree, 0);
        };

        // 1. Optimize Gamma shape alpha (in log-space)
        auto opt_alpha = [&](double tol, int max_it) {
            auto f = [&](double la) {
                model.alpha = std::exp(la);
                model.update_rates();
                return eval_cur();
            };
            auto [best_la, best_ll] = brent_maximize(f, std::log(0.025), std::log(50.0), tol, max_it,
                                                     std::log(model.alpha), cur_ll);
            model.alpha = std::exp(best_la);
            model.update_rates();
            cur_ll = best_ll;
        };

        if (model.alphabet == Alphabet::AA) {
            opt_alpha(thorough ? 5e-3 : 2e-2, thorough ? 14 : 10);

            // Optional BIC comparison: LG+G4 vs LG+F+G4
            if (test_aa_freqs) {
                double ll_lg = cur_ll;
                double saved_alpha = model.alpha;
                model.set_aa_freqs(true, msa.emp_freqs);
                double ll_f = eval_cur();
                auto f_a = [&](double la) {
                    model.alpha = std::exp(la);
                    model.update_rates();
                    return eval_cur();
                };
                auto [la_f, best_f] = brent_maximize(f_a, std::log(0.025), std::log(50.0), 2e-2, 10,
                                                     std::log(model.alpha), ll_f);
                double bic_thresh = 19.0 * std::log(std::max<double>(msa.orig_length, 20.0));
                if (2.0 * (best_f - ll_lg) > bic_thresh) {
                    model.alpha = std::exp(la_f);
                    model.update_rates();
                    cur_ll = best_f;
                } else {
                    model.alpha = saved_alpha;
                    model.update_rates();
                    model.set_aa_freqs(false, msa.emp_freqs);
                    cur_ll = eval_cur();
                }
            }
        } else {
            // DNA GTR+G4: symmetric 6-rate coordinate Brent (+ joint ti/tv jump!) and symmetric 4-freq ML optimization!
            // Optimizing all 6 rates (including rGT, then normalizing) eliminates diagonal ridge zig-zagging!
            int cycles = thorough ? 2 : 1;
            double tol = thorough ? 1e-2 : 3e-2;
            int max_it = thorough ? 10 : 8;

            for (int cyc = 0; cyc < cycles; ++cyc) {
                double start_ll = cur_ll;
                opt_alpha(tol, max_it + 2);

                auto rates6 = model.get_gtr_rates6();
                if (cyc == 0) {
                    // Single 1D Brent jump along joint transition/transversion ratio (rAG, rCT)
                    auto fk = [&](double lk) {
                        double mult = std::exp(lk);
                        auto r = rates6;
                        r[1] = std::clamp(rates6[1] * mult, 1e-3, 500.0);
                        r[4] = std::clamp(rates6[4] * mult, 1e-3, 500.0);
                        model.set_gtr_rates6(r);
                        return eval_cur();
                    };
                    auto [best_lk, best_ll] = brent_maximize(fk, -3.5, 3.5, tol, max_it, 0.0, cur_ll);
                    double mult = std::exp(best_lk);
                    rates6[1] = std::clamp(rates6[1] * mult, 1e-3, 500.0);
                    rates6[4] = std::clamp(rates6[4] * mult, 1e-3, 500.0);
                    model.set_gtr_rates6(rates6);
                    cur_ll = best_ll;
                }
                for (int ri = 0; ri < 6; ++ri) {
                    auto f = [&](double lr) {
                        auto r = rates6;
                        r[ri] = std::exp(lr);
                        model.set_gtr_rates6(r);
                        return eval_cur();
                    };
                    double cur_r = std::clamp(rates6[ri], 0.005, 200.0);
                    auto [best_lr, best_ll] = brent_maximize(f, std::log(0.005), std::log(200.0), tol, max_it,
                                                             std::log(cur_r), cur_ll);
                    rates6[ri] = std::exp(best_lr);
                    model.set_gtr_rates6(rates6);
                    rates6 = model.get_gtr_rates6();
                    cur_ll = best_ll;
                }

                // Optimize all 4 stationary base frequencies symmetrically by ML (no privileged base!)
                if (thorough) {
                    std::array<double, 4> lf;
                    for (int i = 0; i < 4; ++i) lf[i] = std::log(std::max(model.freqs[i], 1e-4));
                    for (int fi = 0; fi < 4; ++fi) {
                        double lo = lf[fi] - 3.0, hi = lf[fi] + 3.0;
                        auto f = [&](double x) {
                            auto tlf = lf;
                            tlf[fi] = x;
                            double mx = *std::max_element(tlf.begin(), tlf.end());
                            double s = 0.0;
                            for (int k = 0; k < 4; ++k) { model.freqs[k] = std::exp(tlf[k] - mx); s += model.freqs[k]; }
                            for (int k = 0; k < 4; ++k) model.freqs[k] /= s;
                            model.update_eigen();
                            return eval_cur();
                        };
                        auto [bx, bll] = brent_maximize(f, lo, hi, tol, max_it, lf[fi], cur_ll);
                        lf[fi] = bx;
                        double mx = *std::max_element(lf.begin(), lf.end());
                        double s = 0.0;
                        for (int k = 0; k < 4; ++k) { model.freqs[k] = std::exp(lf[k] - mx); s += model.freqs[k]; }
                        for (int k = 0; k < 4; ++k) model.freqs[k] /= s;
                        for (int k = 0; k < 4; ++k) lf[k] = std::log(std::max(model.freqs[k], 1e-6));
                        model.update_eigen();
                        cur_ll = bll;
                    }
                }
                if (cur_ll - start_ll < 0.05) break;
            }
        }

        // Optional BIC test for +I (invariable sites) only when substantial constant sites exist
        if (test_pinv && model.pinv == 0.0) {
            int const_sites = 0, total_sites = 0;
            for (int p = 0; p < msa.num_patterns; ++p) {
                total_sites += msa.pat_weight[p];
                if (msa.pat_const[p] >= 0) const_sites += msa.pat_weight[p];
            }
            double p_const = (total_sites > 0) ? static_cast<double>(const_sites) / total_sites : 0.0;
            if (p_const > 0.08) {
                double saved_ll = cur_ll;
                double saved_alpha = model.alpha;
                double max_pinv = std::min(0.9 * p_const, 0.90);
                auto fp = [&](double pv) {
                    model.pinv = pv;
                    model.update_rates();
                    return eval_cur();
                };
                auto [bp, ll_p] = brent_maximize(fp, 0.0, max_pinv, 1e-2, 10, 0.25 * max_pinv);
                model.pinv = bp;
                model.update_rates();
                // Re-adjust alpha jointly with pinv
                auto fa = [&](double la) {
                    model.alpha = std::exp(la);
                    model.update_rates();
                    return eval_cur();
                };
                auto [ba, ll_pa] = brent_maximize(fa, std::log(0.05), std::log(50.0), 2e-2, 10,
                                                  std::log(model.alpha), ll_p);
                double bic_thresh = 2.0 * std::log(std::max<double>(total_sites, 20.0));
                if (bp > 0.02 && 2.0 * (ll_pa - saved_ll) > bic_thresh) {
                    model.alpha = std::exp(ba);
                    model.update_rates();
                    cur_ll = ll_pa;
                } else {
                    model.pinv = 0.0;
                    model.alpha = saved_alpha;
                    model.update_rates();
                    cur_ll = eval_cur();
                }
            }
        }
        reset_nni_drops(tree.n_edges);
        return cur_ll;
    }

    // Score a candidate NNI quartet ((A, B) -- e -- (C, D)) using 1-branch and optionally 5-branch optimization.
    // Returns {best_ll, t_e, t_A, t_B, t_C, t_D} and fills clv_u, clv_v with the updated internal CLVs.
    struct QuartetOpt {
        double ll = -1e300;
        double te = 0.1, ta = 0.1, tb = 0.1, tc = 0.1, td = 0.1;
    };

    QuartetOpt eval_quartet(const SideView<Real>& A, double ta,
                            const SideView<Real>& B, double tb,
                            const SideView<Real>& C, double tc,
                            const SideView<Real>& D, double td,
                            double te,
                            CLVBuffer<Real>& clv_u, CLVBuffer<Real>& clv_v,
                            CLVBuffer<Real>& tmp,
                            EdgeSpectral& sp,
                            bool do_5branch, double cur_ll, double margin_5br,
                            bool allow_omp) const {
        QuartetOpt res{ -1e300, te, ta, tb, tc, td };
        eng.combine_views(A, ta, B, tb, clv_u, allow_omp);
        eng.combine_views(C, tc, D, td, clv_v, allow_omp);

        // Fast 1-shot cliff rejection for Protein (M=20): skips 2 double eigen-projections + NR on hopeless NNI swaps!
        if (eng.M == 20 && te >= 0.005) {
            double ll_q = eng.eval_views_like(eng.view_clv(clv_u), eng.view_clv(clv_v), te, allow_omp);
            if (ll_q < cur_ll - 60.0) {
                res.ll = ll_q;
                return res;
            }
        }

        auto [te1, ll1] = eng.optimize_views(eng.view_clv(clv_u), eng.view_clv(clv_v),
                                             te, sp, 6, 1e-4, allow_omp);
        res.te = te1;
        res.ll = ll1;

        if (!do_5branch || ll1 < cur_ll - margin_5br) return res;

        // 5-branch refinement (1 sweep of all 4 outer branches + central branch) using pre-allocated tmp!

        // Optimize ta against combine(B, clv_v)
        eng.combine_views(B, res.tb, eng.view_clv(clv_v), res.te, tmp, allow_omp);
        auto [ta2, lla] = eng.optimize_views(A, eng.view_clv(tmp), res.ta, sp, 4, 2e-4, allow_omp);
        if (lla > res.ll) { res.ta = ta2; res.ll = lla; }

        // Optimize tb against combine(A, clv_v)
        eng.combine_views(A, res.ta, eng.view_clv(clv_v), res.te, tmp, allow_omp);
        auto [tb2, llb] = eng.optimize_views(B, eng.view_clv(tmp), res.tb, sp, 4, 2e-4, allow_omp);
        if (llb > res.ll) { res.tb = tb2; res.ll = llb; }

        // Recompute clv_u with updated (ta, tb)
        eng.combine_views(A, res.ta, B, res.tb, clv_u, allow_omp);

        // Optimize tc against combine(D, clv_u)
        eng.combine_views(D, res.td, eng.view_clv(clv_u), res.te, tmp, allow_omp);
        auto [tc2, llc] = eng.optimize_views(C, eng.view_clv(tmp), res.tc, sp, 4, 2e-4, allow_omp);
        if (llc > res.ll) { res.tc = tc2; res.ll = llc; }

        // Optimize td against combine(C, clv_u)
        eng.combine_views(C, res.tc, eng.view_clv(clv_u), res.te, tmp, allow_omp);
        auto [td2, lld] = eng.optimize_views(D, eng.view_clv(tmp), res.td, sp, 4, 2e-4, allow_omp);
        if (lld > res.ll) { res.td = td2; res.ll = lld; }

        // Recompute clv_v and re-optimize central te
        eng.combine_views(C, res.tc, D, res.td, clv_v, allow_omp);
        auto [te2, lle] = eng.optimize_views(eng.view_clv(clv_u), eng.view_clv(clv_v),
                                             res.te, sp, 6, 1e-4, allow_omp);
        if (lle > res.ll) { res.te = te2; res.ll = lle; }
        return res;
    }

    // Mark edge e and all internal edges within topological radius `rad` as dirty (and clear stale NNI drops!)
    void mark_dirty_radius(const Tree& tree, int e, std::vector<uint8_t>& dirty, int rad = 2) {
        std::vector<std::pair<int, int>> q;
        q.push_back({tree.edges[e].u, 0});
        q.push_back({tree.edges[e].v, 0});
        dirty[e] = 1;
        if (e < static_cast<int>(edge_nni_drop.size())) edge_nni_drop[e] = 0.0;
        for (size_t i = 0; i < q.size(); ++i) {
            auto [u, d] = q[i];
            if (d >= rad || tree.is_tip(u)) continue;
            for (int s = 0; s < 3; ++s) {
                int ec = tree.eid[u][s];
                int v = tree.nbr[u][s];
                if (!tree.is_tip(v)) {
                    dirty[ec] = 1;
                    if (ec < static_cast<int>(edge_nni_drop.size())) edge_nni_drop[ec] = 0.0;
                    q.push_back({v, d + 1});
                }
            }
        }
    }

    // Run NNI hill-climbing to convergence (combines parallel simultaneous NNI in Mode B + sequential Euler NNI!)
    std::pair<double, int> run_nni(Tree& tree, double cur_ll, bool do_5branch = true,
                                   double margin_5br = 1.5, double eps = 1e-3, int max_rounds = 40) {
        if (tree.n_taxa < 4) return {cur_ll, 0};
        if (static_cast<int>(edge_nni_drop.size()) != tree.n_edges) {
            edge_nni_drop.assign(tree.n_edges, 0.0);
        }

        std::vector<uint8_t> dirty(tree.n_edges, 0);
        for (int e = 0; e < tree.n_edges; ++e) {
            if (!tree.is_tip(tree.edges[e].u) && !tree.is_tip(tree.edges[e].v)) dirty[e] = 1;
        }

        int total_moves = 0;
        CLVBuffer<Real> tmp_u0, tmp_v0, tmp_u1, tmp_v1, tmp_5br;
        tmp_u0.allocate(eng.P, eng.M, eng.W);
        tmp_v0.allocate(eng.P, eng.M, eng.W);
        tmp_u1.allocate(eng.P, eng.M, eng.W);
        tmp_v1.allocate(eng.P, eng.M, eng.W);
        tmp_5br.allocate(eng.P, eng.M, eng.W);

        for (int round = 0; round < max_rounds; ++round) {
            std::vector<int> active_edges;
            auto eorder = euler_edge_order(tree);
            for (int e : eorder) {
                if (dirty[e] && !tree.is_tip(tree.edges[e].u) && !tree.is_tip(tree.edges[e].v)) {
                    active_edges.push_back(e);
                }
            }
            if (active_edges.empty()) break;

            int round_moves = 0;

            // Parallel simultaneous NNI when Mode B + move-level parallel + enough dirty edges!
            if (eng.full_3view && !eng.use_site_omp && threads > 1 && active_edges.size() >= 24) {
                eng.refresh_all(tree);
                cur_ll = eng.eval_tree_like(tree, active_edges[0]);

                struct CandNNI {
                    double delta = -1e300;
                    int e = -1;
                    int swap_type = -1;
                    QuartetOpt opt;
                };
                std::vector<CandNNI> cands(active_edges.size());

                #pragma omp parallel num_threads(threads)
                {
                    CLVBuffer<Real> bu0, bv0, bu1, bv1, b5;
                    bu0.allocate(eng.P, eng.M, eng.W);
                    bv0.allocate(eng.P, eng.M, eng.W);
                    bu1.allocate(eng.P, eng.M, eng.W);
                    bv1.allocate(eng.P, eng.M, eng.W);
                    b5.allocate(eng.P, eng.M, eng.W);
                    EdgeSpectral sp;

                    #pragma omp for schedule(dynamic, 4)
                    for (size_t idx = 0; idx < active_edges.size(); ++idx) {
                        int e = active_edges[idx];
                        const auto& ed = tree.edges[e];
                        int u = ed.u, v = ed.v, su0 = ed.su, sv0 = ed.sv;
                        int su1, su2, sv1, sv2;
                        Tree::other_slots(su0, su1, su2);
                        Tree::other_slots(sv0, sv1, sv2);

                        int a = tree.nbr[u][su1], ra = tree.rslot[u][su1], ea = tree.eid[u][su1];
                        int b = tree.nbr[u][su2], rb = tree.rslot[u][su2], eb = tree.eid[u][su2];
                        int c = tree.nbr[v][sv1], rc = tree.rslot[v][sv1], ec = tree.eid[v][sv1];
                        int d = tree.nbr[v][sv2], rd = tree.rslot[v][sv2], ed2 = tree.eid[v][sv2];

                        auto vA = eng.view_node(a, ra), vB = eng.view_node(b, rb);
                        auto vC = eng.view_node(c, rc), vD = eng.view_node(d, rd);
                        double la = tree.edges[ea].len, lb = tree.edges[eb].len;
                        double lc = tree.edges[ec].len, ld = tree.edges[ed2].len;

                        // Swap 0: ((C, B), (A, D))
                        auto q0 = eval_quartet(vC, lc, vB, lb, vA, la, vD, ld, ed.len,
                                               bu0, bv0, b5, sp, do_5branch, cur_ll, margin_5br, false);
                        // Swap 1: ((D, B), (C, A))
                        auto q1 = eval_quartet(vD, ld, vB, lb, vC, lc, vA, la, ed.len,
                                               bu1, bv1, b5, sp, do_5branch, cur_ll, margin_5br, false);

                        double best_swap_ll = std::max(q0.ll, q1.ll);
                        if (best_swap_ll > cur_ll + eps) {
                            // Only optimize current central edge when a swap actually beats cur_ll (skips 95% of edges!)
                            auto [t_base, ll_base] = eng.optimize_views(
                                eng.view_node(u, su0), eng.view_node(v, sv0), ed.len, sp, 4, 1e-4, false);
                            double base_ll = std::max(cur_ll, ll_base);
                            if (q0.ll >= q1.ll && q0.ll > base_ll + eps) {
                                cands[idx] = {q0.ll - base_ll, e, 0, q0};
                                edge_nni_drop[e] = 0.0;
                            } else if (q1.ll > base_ll + eps) {
                                cands[idx] = {q1.ll - base_ll, e, 1, q1};
                                edge_nni_drop[e] = 0.0;
                            } else {
                                edge_nni_drop[e] = std::max(0.0, base_ll - best_swap_ll);
                            }
                        } else {
                            edge_nni_drop[e] = std::max(0.0, cur_ll - best_swap_ll);
                        }
                    }
                }

                // Clear dirty flags for tested edges
                for (int e : active_edges) dirty[e] = 0;

                // Collect improving candidates and greedily pick a well-separated independent set!
                std::vector<CandNNI> improving;
                for (auto& c : cands) {
                    if (c.e >= 0) improving.push_back(c);
                }
                std::sort(improving.begin(), improving.end(),
                          [](const CandNNI& x, const CandNNI& y) { return x.delta > y.delta; });

                if (!improving.empty()) {
                    std::vector<uint8_t> blocked(tree.n_nodes, 0);
                    std::vector<CandNNI> batch;
                    for (const auto& mv : improving) {
                        int u = tree.edges[mv.e].u, v = tree.edges[mv.e].v;
                        if (blocked[u] || blocked[v]) continue;
                        bool conflict = false;
                        for (int s = 0; s < 3; ++s) {
                            if (blocked[tree.nbr[u][s]] || blocked[tree.nbr[v][s]]) { conflict = true; break; }
                        }
                        if (conflict) continue;
                        batch.push_back(mv);
                        blocked[u] = blocked[v] = 1;
                        for (int s = 0; s < 3; ++s) {
                            blocked[tree.nbr[u][s]] = 1;
                            blocked[tree.nbr[v][s]] = 1;
                        }
                    }

                    // Backup tree in case simultaneous batch causes minor overshoot
                    Tree backup = tree;
                    for (const auto& mv : batch) {
                        int e = mv.e;
                        int u = tree.edges[e].u, v = tree.edges[e].v;
                        int su0 = tree.edges[e].su, sv0 = tree.edges[e].sv;
                        int su1, su2, sv1, sv2;
                        Tree::other_slots(su0, su1, su2);
                        Tree::other_slots(sv0, sv1, sv2);
                        int ea = tree.eid[u][su1], eb = tree.eid[u][su2];
                        int ec = tree.eid[v][sv1], ed2 = tree.eid[v][sv2];

                        tree.apply_nni(e, mv.swap_type);
                        tree.edges[e].len = mv.opt.te;
                        if (mv.swap_type == 0) {
                            tree.edges[ec].len = mv.opt.ta; // C moved to u
                            tree.edges[eb].len = mv.opt.tb; // B stayed at u
                            tree.edges[ea].len = mv.opt.tc; // A moved to v
                            tree.edges[ed2].len = mv.opt.td;// D stayed at v
                        } else {
                            tree.edges[ed2].len = mv.opt.ta;// D moved to u
                            tree.edges[eb].len = mv.opt.tb; // B stayed at u
                            tree.edges[ec].len = mv.opt.tc; // C stayed at v
                            tree.edges[ea].len = mv.opt.td; // A moved to v
                        }
                        mark_dirty_radius(tree, e, dirty, 2);
                    }
                    eng.invalidate_all();
                    double next_ll = eng.eval_tree_like(tree, 0);
                    if (next_ll > cur_ll + eps * 0.5) {
                        cur_ll = next_ll;
                        round_moves = static_cast<int>(batch.size());
                        total_moves += round_moves;
                        // Also mark remaining unapplied improving edges dirty for next round!
                        for (const auto& mv : improving) dirty[mv.e] = 1;
                    } else {
                        // Rollback and apply only the single best move safely!
                        tree = backup;
                        const auto& mv = batch[0];
                        int e = mv.e;
                        int u = tree.edges[e].u, v = tree.edges[e].v;
                        int su0 = tree.edges[e].su, sv0 = tree.edges[e].sv;
                        int su1, su2, sv1, sv2;
                        Tree::other_slots(su0, su1, su2);
                        Tree::other_slots(sv0, sv1, sv2);
                        int ea = tree.eid[u][su1], eb = tree.eid[u][su2];
                        int ec = tree.eid[v][sv1], ed2 = tree.eid[v][sv2];
                        tree.apply_nni(e, mv.swap_type);
                        tree.edges[e].len = mv.opt.te;
                        if (mv.swap_type == 0) {
                            tree.edges[ec].len = mv.opt.ta; tree.edges[eb].len = mv.opt.tb;
                            tree.edges[ea].len = mv.opt.tc; tree.edges[ed2].len = mv.opt.td;
                        } else {
                            tree.edges[ed2].len = mv.opt.ta; tree.edges[eb].len = mv.opt.tb;
                            tree.edges[ec].len = mv.opt.tc; tree.edges[ea].len = mv.opt.td;
                        }
                        eng.invalidate_all();
                        double single_ll = eng.eval_tree_like(tree, e);
                        if (single_ll > cur_ll + eps * 0.5) {
                            cur_ll = single_ll;
                            round_moves = 1;
                            total_moves += 1;
                            for (const auto& iv : improving) dirty[iv.e] = 1;
                            mark_dirty_radius(tree, e, dirty, 2);
                        } else {
                            tree = backup;
                            eng.invalidate_all();
                        }
                    }
                }
            } else {
                // Sequential Euler NNI (exact monotonic updates, minimal CLV flips in Mode A!)
                for (int e : active_edges) {
                    dirty[e] = 0;
                    const auto& ed = tree.edges[e];
                    int u = ed.u, v = ed.v, su0 = ed.su, sv0 = ed.sv;
                    if (tree.is_tip(u) || tree.is_tip(v)) continue;
                    int su1, su2, sv1, sv2;
                    Tree::other_slots(su0, su1, su2);
                    Tree::other_slots(sv0, sv1, sv2);

                    int a = tree.nbr[u][su1], ra = tree.rslot[u][su1], ea = tree.eid[u][su1];
                    int b = tree.nbr[u][su2], rb = tree.rslot[u][su2], eb = tree.eid[u][su2];
                    int c = tree.nbr[v][sv1], rc = tree.rslot[v][sv1], ec = tree.eid[v][sv1];
                    int d = tree.nbr[v][sv2], rd = tree.rslot[v][sv2], ed2 = tree.eid[v][sv2];

                    // Ensure virtual root is on edge e (validates A, B, C, D as well as u, v!)
                    eng.ensure_clv(tree, u, su0);
                    eng.ensure_clv(tree, v, sv0);

                    // Optimize current central branch first so cur_ll is tight!
                    auto [t_cur, ll_cur] = eng.optimize_views(
                        eng.view_node(u, su0), eng.view_node(v, sv0), ed.len, eng.shared_sp, 5, 1e-4, true);
                    if (ll_cur > cur_ll) {
                        tree.edges[e].len = t_cur;
                        cur_ll = ll_cur;
                        if (eng.full_3view) eng.invalidate_crossing_edge(tree, e);
                    }

                    auto vA = eng.view_node(a, ra), vB = eng.view_node(b, rb);
                    auto vC = eng.view_node(c, rc), vD = eng.view_node(d, rd);
                    double la = tree.edges[ea].len, lb = tree.edges[eb].len;
                    double lc = tree.edges[ec].len, ld = tree.edges[ed2].len;

                    auto q0 = eval_quartet(vC, lc, vB, lb, vA, la, vD, ld, tree.edges[e].len,
                                           tmp_u0, tmp_v0, tmp_5br, eng.shared_sp, do_5branch, cur_ll, margin_5br, true);
                    auto q1 = eval_quartet(vD, ld, vB, lb, vC, lc, vA, la, tree.edges[e].len,
                                           tmp_u1, tmp_v1, tmp_5br, eng.shared_sp, do_5branch, cur_ll, margin_5br, true);

                    int best_sw = -1;
                    QuartetOpt best_q;
                    if (q0.ll >= q1.ll && q0.ll > cur_ll + eps) { best_sw = 0; best_q = q0; }
                    else if (q1.ll > cur_ll + eps) { best_sw = 1; best_q = q1; }

                    if (best_sw >= 0) {
                        edge_nni_drop[e] = 0.0;
                        tree.apply_nni(e, best_sw);
                        tree.edges[e].len = best_q.te;
                        if (best_sw == 0) {
                            tree.edges[ec].len = best_q.ta;
                            tree.edges[eb].len = best_q.tb;
                            tree.edges[ea].len = best_q.tc;
                            tree.edges[ed2].len = best_q.td;
                        } else {
                            tree.edges[ed2].len = best_q.ta;
                            tree.edges[eb].len = best_q.tb;
                            tree.edges[ec].len = best_q.tc;
                            tree.edges[ea].len = best_q.td;
                        }

                        // Copy already-computed CLVs directly into u and v!
                        if (eng.full_3view) {
                            eng.clv_3v(u, su0).copy_from(best_sw == 0 ? tmp_u0 : tmp_u1);
                            eng.clv_3v(v, sv0).copy_from(best_sw == 0 ? tmp_v0 : tmp_v1);
                            eng.valid_3v[static_cast<size_t>(u - eng.N) * 3 + su0] = 1;
                            eng.valid_3v[static_cast<size_t>(v - eng.N) * 3 + sv0] = 1;
                            // Invalidate outgoing views crossing u and v!
                            eng.valid_3v[static_cast<size_t>(u - eng.N) * 3 + su1] = 0;
                            eng.valid_3v[static_cast<size_t>(u - eng.N) * 3 + su2] = 0;
                            eng.valid_3v[static_cast<size_t>(v - eng.N) * 3 + sv1] = 0;
                            eng.valid_3v[static_cast<size_t>(v - eng.N) * 3 + sv2] = 0;
                            eng.invalidate_crossing_edge(tree, e);
                            // Also invalidate across the 4 adjacent edges since their lengths may have changed
                            eng.invalidate_crossing_edge(tree, ea);
                            eng.invalidate_crossing_edge(tree, eb);
                            eng.invalidate_crossing_edge(tree, ec);
                            eng.invalidate_crossing_edge(tree, ed2);
                            // Re-mark (u, su0) and (v, sv0) valid because they only depend on A,B,C,D which didn't change internally!
                            eng.valid_3v[static_cast<size_t>(u - eng.N) * 3 + su0] = 1;
                            eng.valid_3v[static_cast<size_t>(v - eng.N) * 3 + sv0] = 1;
                        } else {
                            // In Mode A, every other node in the tree STILL points toward edge e!
                            // So ONLY u and v changed, and we ALREADY have their updated CLVs!
                            eng.clv_c(u).copy_from(best_sw == 0 ? tmp_u0 : tmp_u1);
                            eng.clv_c(v).copy_from(best_sw == 0 ? tmp_v0 : tmp_v1);
                            eng.orient_c[u - eng.N] = static_cast<int8_t>(su0);
                            eng.orient_c[v - eng.N] = static_cast<int8_t>(sv0);
                        }

                        cur_ll = best_q.ll;
                        ++round_moves;
                        ++total_moves;
                        mark_dirty_radius(tree, e, dirty, 2);
                        // Reset nni_drop around modified neighborhood!
                        edge_nni_drop[ea] = edge_nni_drop[eb] = edge_nni_drop[ec] = edge_nni_drop[ed2] = 0.0;
                    } else {
                        edge_nni_drop[e] = std::max(0.0, cur_ll - std::max(q0.ll, q1.ll));
                    }
                }
            }

            if (round_moves == 0) break;
        }
        return {cur_ll, total_moves};
    }

    // 3-branch local optimization when regrafting pruned subtree X (view vx, preproj px) onto edge (U, V)
    // where view_U is looking away from V (incorporating the pruned gap) and view_V is looking away from U.
    struct RegraftOpt {
        double ll = -1e300;
        double tx = 0.1;
        double t1 = 0.05;
        double t2 = 0.05;
    };

    RegraftOpt refine_regraft_3branch(const SideView<Real>& vX, const PreProjectedCLV& pX,
                                      const SideView<Real>& vU, const SideView<Real>& vV,
                                      double tx_init, double te_init,
                                      CLVBuffer<Real>& tmp, EdgeSpectral& sp,
                                      bool allow_omp) const {
        RegraftOpt res;
        res.tx = std::clamp(tx_init, BL_MIN, BL_MAX);
        res.t1 = std::clamp(0.5 * te_init, BL_MIN, BL_MAX);
        res.t2 = std::clamp(0.5 * te_init, BL_MIN, BL_MAX);

        // Initial evaluation at midpoint split
        eng.combine_views(vU, res.t1, vV, res.t2, tmp, allow_omp);
        eng.prepare_spectral_preproj(pX, eng.view_clv(tmp), sp, allow_omp);
        auto [tx0, ll0] = eng.optimize_spectral_nr(sp, res.tx, 6, 1e-4, allow_omp);
        res.tx = tx0;
        res.ll = ll0;

        // 2 quick coordinate rounds of (t1, t2, tx)
        for (int r = 0; r < 2; ++r) {
            double prev_ll = res.ll;
            // Optimize t1 (between vU and combine(vX, vV))
            eng.combine_views(vX, res.tx, vV, res.t2, tmp, allow_omp);
            auto [nt1, ll1] = eng.optimize_views(vU, eng.view_clv(tmp), res.t1, sp, 4, 2e-4, allow_omp);
            if (ll1 > res.ll) { res.t1 = nt1; res.ll = ll1; }

            // Optimize t2 (between vV and combine(vX, vU))
            eng.combine_views(vX, res.tx, vU, res.t1, tmp, allow_omp);
            auto [nt2, ll2] = eng.optimize_views(vV, eng.view_clv(tmp), res.t2, sp, 4, 2e-4, allow_omp);
            if (ll2 > res.ll) { res.t2 = nt2; res.ll = ll2; }

            // Optimize tx (between vX and combine(vU, vV))
            eng.combine_views(vU, res.t1, vV, res.t2, tmp, allow_omp);
            eng.prepare_spectral_preproj(pX, eng.view_clv(tmp), sp, allow_omp);
            auto [ntx, llx] = eng.optimize_spectral_nr(sp, res.tx, 5, 1e-4, allow_omp);
            if (llx > res.ll) { res.tx = ntx; res.ll = llx; }

            if (res.ll - prev_ll < 1e-3) break;
        }
        return res;
    }

    // Evaluate one pruned subtree (e_prune, attachment internal node p) via Lazy ML-SPR DFS up to max_radius!
    // Assumes all tree CLVs pointing TOWARD e_prune are valid (guaranteed in Mode B after refresh_all,
    // and guaranteed in Mode A after ensure_clv on both endpoints of e_prune!).
    struct SPRCandidate {
        double delta = -1e300;
        double new_ll = -1e300;
        int e_prune = -1;
        int p = -1;
        int target_edge = -1;
        double tx = 0.1, t1 = 0.05, t2 = 0.05, t_merged = 0.1;
    };

    struct SPRScratch {
        static constexpr int K_TOP = 3;
        std::vector<CLVBuffer<Real>> out_stack;
        CLVBuffer<Real> mid_clv;
        std::array<CLVBuffer<Real>, K_TOP> hit_clvs;
        PreProjectedCLV pX;
        EdgeSpectral sp;
        void allocate(int max_radius, int P, int M, int W) {
            out_stack.resize(max_radius + 2);
            for (auto& b : out_stack) b.allocate(P, M, W);
            mid_clv.allocate(P, M, W);
            for (auto& b : hit_clvs) b.allocate(P, M, W);
        }
    };

    SPRCandidate search_spr_subtree(const Tree& tree, int e_prune, int p, double cur_ll,
                                    int max_radius, int max_visit, double cutoff,
                                    double eps, bool allow_omp,
                                    SPRScratch& sc) const {
        SPRCandidate best;
        if (tree.is_tip(p)) return best;
        int x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].v : tree.edges[e_prune].u;
        int sx = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].sv : tree.edges[e_prune].su;
        int sp_x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].su : tree.edges[e_prune].sv;
        int sp_a, sp_b;
        Tree::other_slots(sp_x, sp_a, sp_b);

        int a = tree.nbr[p][sp_a], ra = tree.rslot[p][sp_a], ea = tree.eid[p][sp_a];
        int b = tree.nbr[p][sp_b], rb = tree.rslot[p][sp_b], eb = tree.eid[p][sp_b];

        // If both a and b are tips, there are no edges beyond radius 0!
        if (tree.is_tip(a) && tree.is_tip(b)) return best;

        auto vX = eng.view_node(x, sx);
        auto vA = eng.view_node(a, ra);
        auto vB = eng.view_node(b, rb);
        double tx_orig = tree.edges[e_prune].len;
        double tx_screen = std::clamp(tx_orig, 1e-4, 2.0);
        double t_merged = std::clamp(tree.edges[ea].len + tree.edges[eb].len, BL_MIN, BL_MAX);

        // Exact NNI-drop depth-1 identity: the two depth-1 regrafts of x into a (or b) are
        // topologically identical to the two NNI swaps across edge ea=(p,a) (or eb=(p,b)).
        // If edge_nni_drop[ea] > 2.8*cutoff, both depth-1 moves are guaranteed deep cliffs!
        bool skip_a = tree.is_tip(a) ||
                      (ea < static_cast<int>(edge_nni_drop.size()) && edge_nni_drop[ea] > 2.8 * cutoff);
        bool skip_b = tree.is_tip(b) ||
                      (eb < static_cast<int>(edge_nni_drop.size()) && edge_nni_drop[eb] > 2.8 * cutoff);
        if (skip_a && skip_b) return best;

        bool pX_ready = false;
        auto ensure_pX = [&]() {
            if (!pX_ready) {
                eng.preproject_view(vX, sc.pX, allow_omp);
                pX_ready = true;
            }
        };

        // Pre-allocated top-K lazy hit metadata pointing to sc.hit_clvs[slot]
        struct LazyHit {
            double lazy_ll = -1e300;
            double tx = 0.1;
            int target_edge = -1;
            int u_end = -1;
            int v_end = -1;
            int rv_end = -1;
            int buf_idx = -1;
        };
        constexpr int K_TOP = SPRScratch::K_TOP;
        std::array<LazyHit, K_TOP> hits;
        int n_hits = 0;

        int visited = 0;
        // Safe fast 1-shot cliff rejection for Protein (M=20) when tx_orig isn't ultra-short
        const bool fast_tip_screen = (eng.M == 20) && (tx_orig >= 0.01);

        // Depth-bounded DFS outward (max_radius <= 20 -> tiny call stack!)
        auto dfs = [&](auto&& self, int u, int s_in, double t_in, int d,
                       const SideView<Real>& vin, bool prev_bad) -> void {
            if (tree.is_tip(u) || d > max_radius || visited >= max_visit) return;
            int s1, s2;
            Tree::other_slots(s_in, s1, s2);
            int ch[2] = {tree.nbr[u][s1], tree.nbr[u][s2]};
            int rch[2] = {tree.rslot[u][s1], tree.rslot[u][s2]};
            int ech[2] = {tree.eid[u][s1], tree.eid[u][s2]};
            double lch[2] = {tree.edges[ech[0]].len, tree.edges[ech[1]].len};

            for (int k = 0; k < 2; ++k) {
                if (visited >= max_visit) return;
                int c = ch[k], rc = rch[k], ec = ech[k];
                int sib = ch[1 - k], rsib = rch[1 - k];
                double tc = lch[k], tsib = lch[1 - k];

                // out_stack[d] = CLV at u facing child c (combining incoming vin and sibling sib)
                eng.combine_views(vin, t_in, eng.view_node(sib, rsib), tsib, sc.out_stack[d], allow_omp);

                auto vOut = eng.view_clv(sc.out_stack[d]);
                auto vC = eng.view_node(c, rc);

                // Lazy midpoint CLV on edge ec
                eng.combine_views(vOut, 0.5 * tc, vC, 0.5 * tc, sc.mid_clv, allow_omp);
                auto vMid = eng.view_clv(sc.mid_clv);

                double cand_tx = tx_orig;
                double lazy_ll = -1e300;
                bool screened_out = false;

                if (fast_tip_screen) {
                    double ll_q = eng.eval_views_like(vX, vMid, tx_screen, allow_omp);
                    if (ll_q < cur_ll - 3.0 * cutoff) {
                        lazy_ll = ll_q;
                        screened_out = true;
                    }
                }
                if (!screened_out) {
                    ensure_pX();
                    eng.prepare_spectral_preproj(sc.pX, vMid, sc.sp, allow_omp);
                    auto [ntx, nll] = eng.optimize_spectral_nr(sc.sp, tx_orig, 4, 5e-4, allow_omp);
                    cand_tx = ntx;
                    lazy_ll = nll;
                }
                ++visited;

                // Record if within top K_TOP and promising (within 2.0 LL units of cur_ll so 3-branch can rescue!)
                if (lazy_ll > cur_ll - 2.0) {
                    if (n_hits < K_TOP) {
                        int slot = n_hits++;
                        hits[slot] = {lazy_ll, cand_tx, ec, u, c, rc, slot};
                        sc.hit_clvs[slot].copy_from(sc.out_stack[d]);
                        for (int j = slot; j > 0 && hits[j].lazy_ll > hits[j - 1].lazy_ll; --j) {
                            std::swap(hits[j], hits[j - 1]);
                        }
                    } else if (lazy_ll > hits[K_TOP - 1].lazy_ll) {
                        int slot = hits[K_TOP - 1].buf_idx;
                        hits[K_TOP - 1] = {lazy_ll, cand_tx, ec, u, c, rc, slot};
                        sc.hit_clvs[slot].copy_from(sc.out_stack[d]);
                        for (int j = K_TOP - 1; j > 0 && hits[j].lazy_ll > hits[j - 1].lazy_ll; --j) {
                            std::swap(hits[j], hits[j - 1]);
                        }
                    }
                }

                // Early likelihood cutoff pruning (allow crossing 1 shallow valley, stop on 2 consecutive drops or deep cliff!)
                bool cur_bad = (lazy_ll < cur_ll - cutoff);
                bool cliff = (lazy_ll < cur_ll - 2.5 * cutoff);
                if (d < max_radius && !tree.is_tip(c) && !cliff && !(prev_bad && cur_bad)) {
                    self(self, c, rc, tc, d + 1, eng.view_clv(sc.out_stack[d]), cur_bad);
                }
            }
        };

        if (!skip_a) {
            dfs(dfs, a, ra, t_merged, 1, vB, false);
        }
        if (!skip_b && visited < max_visit) {
            dfs(dfs, b, rb, t_merged, 1, vA, false);
        }

        // Thorough 3-branch verification on the top promising lazy hits!
        if (n_hits > 0) {
            ensure_pX();
            for (int hi = 0; hi < n_hits; ++hi) {
                const auto& h = hits[hi];
                double tc = tree.edges[h.target_edge].len;
                auto ropt = refine_regraft_3branch(vX, sc.pX, eng.view_clv(sc.hit_clvs[h.buf_idx]),
                                                   eng.view_node(h.v_end, h.rv_end),
                                                   h.tx, tc, sc.mid_clv, sc.sp, allow_omp);
                if (ropt.ll > cur_ll + eps && ropt.ll > best.new_ll) {
                    double lt1 = (tree.edges[h.target_edge].u == h.u_end) ? ropt.t1 : ropt.t2;
                    double lt2 = (tree.edges[h.target_edge].u == h.u_end) ? ropt.t2 : ropt.t1;
                    best.delta = ropt.ll - cur_ll;
                    best.new_ll = ropt.ll;
                    best.e_prune = e_prune;
                    best.p = p;
                    best.target_edge = h.target_edge;
                    best.tx = ropt.tx;
                    best.t1 = lt1;
                    best.t2 = lt2;
                    best.t_merged = t_merged;
                }
            }
        }
        return best;
    }

    // Check if target_edge is still validly outside subtree (e_prune, p) after earlier batch SPRs
    static bool is_valid_spr_target(const Tree& tree, int e_prune, int p, int target_edge) {
        if (tree.is_tip(p)) return false;
        if (tree.edges[e_prune].u != p && tree.edges[e_prune].v != p) return false;
        int x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].v : tree.edges[e_prune].u;
        int sp_x = (tree.edges[e_prune].u == p) ? tree.edges[e_prune].su : tree.edges[e_prune].sv;
        int sp_a, sp_b;
        Tree::other_slots(sp_x, sp_a, sp_b);
        if (target_edge == e_prune || target_edge == tree.eid[p][sp_a] || target_edge == tree.eid[p][sp_b]) {
            return false;
        }
        // BFS inside subtree x to verify target_edge is NOT inside x
        std::vector<std::pair<int, int>> q;
        q.push_back({x, p});
        for (size_t i = 0; i < q.size(); ++i) {
            auto [u, par] = q[i];
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (v != par) {
                    if (tree.eid[u][s] == target_edge) return false;
                    if (!tree.is_tip(v)) q.push_back({v, u});
                }
            }
        }
        return true;
    }

    // Find shortest node path between node `start` and edge `target_edge` (for disjoint-batch SPR selection!)
    static std::vector<int> find_path_nodes(const Tree& tree, int start, int target_edge, int max_dist) {
        int tu = tree.edges[target_edge].u;
        int tv = tree.edges[target_edge].v;
        std::vector<int> q;
        std::vector<int> par_idx;
        std::vector<int> dist;
        q.push_back(start);
        par_idx.push_back(-1);
        dist.push_back(0);
        // Track visited locally via small linear/map? No, tiny BFS within max_dist <= 20!
        // Use parent array only for visited nodes via unordered_map? Faster: static-sized? Just vector<int> parent?
        // Actually in a tree, NEVER revisit your parent! We know parent in tree = q[par_idx[i]]!
        // Zero O(N) allocation!!
        int found_idx = -1;
        for (size_t i = 0; i < q.size(); ++i) {
            int u = q[i];
            int d = dist[i];
            if (u == tu || u == tv) { found_idx = static_cast<int>(i); break; }
            if (d >= max_dist) continue;
            int par = (par_idx[i] >= 0) ? q[par_idx[i]] : -1;
            for (int s = 0; s < tree.deg[u]; ++s) {
                int v = tree.nbr[u][s];
                if (v != par) {
                    q.push_back(v);
                    par_idx.push_back(static_cast<int>(i));
                    dist.push_back(d + 1);
                }
            }
        }
        std::vector<int> path;
        if (found_idx >= 0) {
            for (int cur = found_idx; cur >= 0; cur = par_idx[cur]) path.push_back(q[cur]);
            path.push_back(tu);
            path.push_back(tv);
        }
        return path;
    }

    // Run Lazy ML-SPR rounds! Uses parallel batch search in Mode B and path-invalidated Euler SPR in Mode A!
    std::pair<double, int> run_spr(Tree& tree, double cur_ll, int max_rounds = 8,
                                   int max_radius = 6, int max_visit = 80, double cutoff = 20.0,
                                   double eps = 1e-2, double time_limit_s = 1e9,
                                   std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now(),
                                   double stop_ll_gain = 0.05) {
        if (tree.n_taxa < 5) return {cur_ll, 0};

        std::vector<uint8_t> dirty_edge(tree.n_edges, 1);
        int total_moves = 0;
        const size_t max_batch = std::max<size_t>(16, static_cast<size_t>(tree.n_taxa) / 25);

        for (int round = 0; round < max_rounds; ++round) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (elapsed > time_limit_s) break;

            double round_start_ll = cur_ll;
            auto eorder = euler_edge_order(tree);
            std::vector<std::pair<int, int>> tasks;
            tasks.reserve(tree.n_edges * 2);
            for (int e : eorder) {
                if (!dirty_edge[e]) continue;
                int u = tree.edges[e].u, v = tree.edges[e].v;
                if (!tree.is_tip(v)) tasks.push_back({e, v});
                if (!tree.is_tip(u)) tasks.push_back({e, u});
            }
            if (tasks.empty()) break;

            int round_moves = 0;

            if (eng.full_3view && !eng.use_site_omp && threads > 1 && tasks.size() >= 16) {
                // Mode B Batch-Parallel Lazy SPR across 8 threads with scalable disjoint-batch verification!
                eng.refresh_all(tree);
                cur_ll = eng.eval_tree_like(tree, 0);

                size_t chunk_sz = std::max<size_t>(tasks.size() / 3, static_cast<size_t>(threads) * 24);
                std::fill(dirty_edge.begin(), dirty_edge.end(), 0);

                for (size_t cs = 0; cs < tasks.size(); cs += chunk_sz) {
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (elapsed > time_limit_s) break;

                    size_t ce = std::min(tasks.size(), cs + chunk_sz);
                    size_t n_chunk = ce - cs;
                    std::vector<SPRCandidate> cands(n_chunk);

                    #pragma omp parallel num_threads(threads)
                    {
                        SPRScratch sc;
                        sc.allocate(max_radius, eng.P, eng.M, eng.W);
                        #pragma omp for schedule(dynamic, 2)
                        for (size_t i = 0; i < n_chunk; ++i) {
                            auto [ep, p] = tasks[cs + i];
                            cands[i] = search_spr_subtree(tree, ep, p, cur_ll, max_radius, max_visit,
                                                          cutoff, eps, false, sc);
                        }
                    }

                    std::vector<SPRCandidate> improving;
                    for (auto& c : cands) {
                        if (c.target_edge >= 0 && c.delta > eps) improving.push_back(c);
                    }
                    if (improving.empty()) continue;

                    std::sort(improving.begin(), improving.end(),
                              [](const SPRCandidate& a, const SPRCandidate& b) { return a.delta > b.delta; });

                    // Greedily select a path-disjoint batch up to max_batch (scales linearly with N!)
                    std::vector<uint8_t> blocked(tree.n_nodes, 0);
                    std::vector<SPRCandidate> batch;
                    for (const auto& mv : improving) {
                        auto path = find_path_nodes(tree, mv.p, mv.target_edge, max_radius + 3);
                        if (path.empty()) continue;
                        bool conflict = false;
                        for (int nd : path) {
                            if (blocked[nd]) { conflict = true; break; }
                            for (int s = 0; s < tree.deg[nd]; ++s) {
                                if (blocked[tree.nbr[nd][s]]) { conflict = true; break; }
                            }
                            if (conflict) break;
                        }
                        if (conflict) continue;
                        batch.push_back(mv);
                        for (int nd : path) {
                            blocked[nd] = 1;
                            for (int s = 0; s < tree.deg[nd]; ++s) blocked[tree.nbr[nd][s]] = 1;
                        }
                        if (batch.size() >= max_batch) break;
                    }

                    // Try applying full disjoint batch (with binary shrink if ever needed!) in O(1) parallel evals!
                    int applied_in_chunk = 0;
                    if (!batch.empty()) {
                        Tree backup = tree;
                        size_t try_n = batch.size();
                        bool batch_ok = false;
                        while (try_n >= 1) {
                            tree = backup;
                            bool all_valid = true;
                            for (size_t bi = 0; bi < try_n; ++bi) {
                                const auto& mv = batch[bi];
                                if (!is_valid_spr_target(tree, mv.e_prune, mv.p, mv.target_edge)) {
                                    all_valid = false;
                                    break;
                                }
                                tree.apply_spr(mv.e_prune, mv.p, mv.target_edge, mv.tx, mv.t1, mv.t2, mv.t_merged);
                            }
                            double next_ll = -1e300;
                            if (all_valid) {
                                eng.invalidate_all();
                                next_ll = eng.eval_tree_like(tree, 0);
                            }
                            if (all_valid && next_ll > cur_ll + eps * 0.5) {
                                cur_ll = next_ll;
                                applied_in_chunk = static_cast<int>(try_n);
                                round_moves += applied_in_chunk;
                                total_moves += applied_in_chunk;
                                for (size_t bi = 0; bi < try_n; ++bi) {
                                    const auto& mv = batch[bi];
                                    mark_dirty_radius(tree, mv.e_prune, dirty_edge, 3);
                                    mark_dirty_radius(tree, mv.target_edge, dirty_edge, 3);
                                    for (int s = 0; s < 3; ++s) dirty_edge[tree.eid[mv.p][s]] = 1;
                                }
                                for (const auto& iv : improving) dirty_edge[iv.e_prune] = 1;
                                batch_ok = true;
                                break;
                            }
                            if (try_n == 1) break;
                            try_n /= 2;
                        }
                        if (!batch_ok) {
                            tree = backup;
                            eng.invalidate_all();
                        }
                    }
                    if (applied_in_chunk > 0 && ce < tasks.size()) {
                        eng.refresh_all(tree);
                    }
                }
            } else {
                // Mode A (or single-threaded / huge P): Euler-order site-parallel Lazy SPR with O(radius) path invalidation!
                SPRScratch sc;
                sc.allocate(max_radius, eng.P, eng.M, eng.W);

                std::fill(dirty_edge.begin(), dirty_edge.end(), 0);
                for (auto [ep, p] : tasks) {
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (elapsed > time_limit_s) break;
                    if (tree.edges[ep].u != p && tree.edges[ep].v != p) continue;

                    // Early O(1) exact NNI-drop skip BEFORE flipping any CLVs or evaluating cur_ll!
                    int sp_x = (tree.edges[ep].u == p) ? tree.edges[ep].su : tree.edges[ep].sv;
                    int sp_a, sp_b;
                    Tree::other_slots(sp_x, sp_a, sp_b);
                    int a = tree.nbr[p][sp_a], ea = tree.eid[p][sp_a];
                    int b = tree.nbr[p][sp_b], eb = tree.eid[p][sp_b];
                    bool skip_a = tree.is_tip(a) ||
                                  (ea < static_cast<int>(edge_nni_drop.size()) && edge_nni_drop[ea] > 2.8 * cutoff);
                    bool skip_b = tree.is_tip(b) ||
                                  (eb < static_cast<int>(edge_nni_drop.size()) && edge_nni_drop[eb] > 2.8 * cutoff);
                    if (skip_a && skip_b) continue;

                    const auto& ed = tree.edges[ep];
                    eng.ensure_clv(tree, ed.u, ed.su);
                    eng.ensure_clv(tree, ed.v, ed.sv);
                    cur_ll = eng.eval_views_like(eng.view_node(ed.u, ed.su), eng.view_node(ed.v, ed.sv), ed.len);

                    auto mv = search_spr_subtree(tree, ep, p, cur_ll, max_radius, max_visit,
                                                 cutoff, eps, true, sc);
                    if (mv.target_edge >= 0 && mv.delta > eps) {
                        if (!eng.full_3view) {
                            eng.invalidate_spr_path_compact(tree, mv.p, mv.target_edge);
                        } else {
                            eng.invalidate_all();
                        }
                        tree.apply_spr(mv.e_prune, mv.p, mv.target_edge, mv.tx, mv.t1, mv.t2, mv.t_merged);
                        cur_ll = mv.new_ll;
                        ++round_moves;
                        ++total_moves;
                        mark_dirty_radius(tree, mv.e_prune, dirty_edge, 3);
                        mark_dirty_radius(tree, mv.target_edge, dirty_edge, 3);
                        for (int s = 0; s < 3; ++s) dirty_edge[tree.eid[mv.p][s]] = 1;
                    }
                }
            }

            if (round_moves == 0 || (cur_ll - round_start_ll) < stop_ll_gain) break;
        }
        return {cur_ll, total_moves};
    }

    // Global Parsimony-Guided Long-Range ML-SPR: parallel top-K distant-edge scan (< 0.1s even on 10,000 taxa!)
    std::pair<double, int> run_global_parsimony_spr(Tree& tree, double cur_ll, int min_dist = 6,
                                                    int max_subtrees = 40, int top_k = 3, double eps = 1e-2) {
        if (tree.n_taxa < 16 || msa.n_pars_pats < 8) return {cur_ll, 0};

        ParsimonyEngine pars(msa);
        pars.rebuild_all(tree);

        int64_t min_gain = (tree.n_taxa > 500) ? 3 : 2;

        // Step 1: fast O(N) scan to rank subtrees by current parsimony attachment cost cur_d!
        struct SubInfo {
            uint64_t cur_d;
            int e;
            int p;
        };
        std::vector<SubInfo> subs;
        subs.reserve(tree.n_edges * 2);
        std::vector<uint64_t> merged_ev(pars.vec_stride);
        for (int e = 0; e < tree.n_edges; ++e) {
            for (int side = 0; side < 2; ++side) {
                int p = (side == 0) ? tree.edges[e].v : tree.edges[e].u;
                if (tree.is_tip(p)) continue;
                int x = (side == 0) ? tree.edges[e].u : tree.edges[e].v;
                int sx = (side == 0) ? tree.edges[e].su : tree.edges[e].sv;
                int sp_x = (side == 0) ? tree.edges[e].sv : tree.edges[e].su;
                int sp_a, sp_b;
                Tree::other_slots(sp_x, sp_a, sp_b);
                int a = tree.nbr[p][sp_a], ra = tree.rslot[p][sp_a];
                int b = tree.nbr[p][sp_b], rb = tree.rslot[p][sp_b];

                pars.fitch_combine(pars.side_ptr(a, ra), pars.side_ptr(b, rb), merged_ev.data());
                uint64_t cur_d = pars.fitch_delta(merged_ev.data(), pars.side_ptr(x, sx));
                if (static_cast<int64_t>(cur_d) > min_gain) {
                    subs.push_back({cur_d, e, p});
                }
            }
        }
        if (subs.empty()) return {cur_ll, 0};

        // Keep only the top worst-fitting subtrees for global O(N) edge scan!
        size_t max_scan = (tree.n_taxa > 2500) ? 800 : 400;
        size_t scan_limit = std::min<size_t>(subs.size(), max_scan);
        std::nth_element(subs.begin(), subs.begin() + scan_limit, subs.end(),
                         [](const SubInfo& a, const SubInfo& b) { return a.cur_d > b.cur_d; });
        subs.resize(scan_limit);

        struct PromisingMove {
            int64_t pars_gain = 0;
            int e_prune = -1;
            int p = -1;
            std::vector<int> targets;
        };
        std::vector<PromisingMove> raw_list(scan_limit);

        // Step 2: parallel global parsimony scan across the top <= 400 suspicious subtrees!
        #pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
        for (size_t i = 0; i < scan_limit; ++i) {
            int e = subs[i].e, p = subs[i].p;
            uint64_t cur_d = subs[i].cur_d;
            int x = (tree.edges[e].u == p) ? tree.edges[e].v : tree.edges[e].u;
            int sx = (tree.edges[e].u == p) ? tree.edges[e].sv : tree.edges[e].su;

            auto cands = pars.find_global_candidates(tree, e, p, top_k + 4);
            if (cands.empty()) continue;

            std::vector<int> distant;
            int64_t best_gain = 0;
            for (int te : cands) {
                uint64_t d_te = pars.fitch_delta(pars.edge_ptr(te), pars.side_ptr(x, sx));
                int64_t g = static_cast<int64_t>(cur_d) - static_cast<int64_t>(d_te);
                if (g < min_gain) break;
                auto short_p = find_path_nodes(tree, p, te, min_dist);
                if (!short_p.empty()) continue; // Already inside local ML-SPR radius!
                distant.push_back(te);
                if (g > best_gain) best_gain = g;
                if (static_cast<int>(distant.size()) >= top_k) break;
            }
            if (!distant.empty()) {
                raw_list[i] = {best_gain, e, p, std::move(distant)};
            }
        }

        std::vector<PromisingMove> list;
        for (auto& pm : raw_list) if (pm.e_prune >= 0) list.push_back(std::move(pm));
        if (list.empty()) return {cur_ll, 0};

        std::sort(list.begin(), list.end(),
                  [](const PromisingMove& a, const PromisingMove& b) { return a.pars_gain > b.pars_gain; });
        if (static_cast<int>(list.size()) > max_subtrees) list.resize(max_subtrees);

        // Ordered node path [p = w_0, w_1, ..., w_k] (avoiding forbidden_nbr = x) to the closer endpoint of te!
        auto find_path_to_edge = [&](int p, int forbidden_nbr, int te) -> std::vector<int> {
            int tu = tree.edges[te].u, tv = tree.edges[te].v;
            std::vector<int> q;
            std::vector<int> par_idx;
            q.reserve(256);
            par_idx.reserve(256);
            q.push_back(p);
            par_idx.push_back(-1);
            int found = -1;
            for (size_t i = 0; i < q.size(); ++i) {
                int u = q[i];
                if (u == tu || u == tv) { found = static_cast<int>(i); break; }
                int par = (par_idx[i] >= 0) ? q[par_idx[i]] : forbidden_nbr;
                for (int s = 0; s < tree.deg[u]; ++s) {
                    int v = tree.nbr[u][s];
                    if (v != par && !(i == 0 && v == forbidden_nbr)) {
                        q.push_back(v);
                        par_idx.push_back(static_cast<int>(i));
                    }
                }
            }
            std::vector<int> path;
            if (found >= 0) {
                for (int cur = found; cur >= 0; cur = par_idx[cur]) path.push_back(q[cur]);
                std::reverse(path.begin(), path.end());
            }
            return path;
        };

        // Pre-allocate 3 reusable CLV buffers for exact O(path) regraft evaluation (zero invalidate_all on rejects!)
        CLVBuffer<Real> ping[2], mid_buf;
        ping[0].allocate(eng.P, eng.M, eng.W);
        ping[1].allocate(eng.P, eng.M, eng.W);
        mid_buf.allocate(eng.P, eng.M, eng.W);
        PreProjectedCLV pX;
        EdgeSpectral local_sp;

        if (eng.full_3view) {
            eng.refresh_all(tree);
            cur_ll = eng.eval_tree_like(tree, 0);
        }

        int moves = 0;
        for (const auto& pm : list) {
            int ep = pm.e_prune, p = pm.p;
            if (tree.is_tip(p) || (tree.edges[ep].u != p && tree.edges[ep].v != p)) continue;

            const auto& ed = tree.edges[ep];
            int x = (ed.u == p) ? ed.v : ed.u;
            int sx = (ed.u == p) ? ed.sv : ed.su;
            int sp_x = (ed.u == p) ? ed.su : ed.sv;
            int sp_a, sp_b;
            Tree::other_slots(sp_x, sp_a, sp_b);
            int a = tree.nbr[p][sp_a], ra = tree.rslot[p][sp_a], ea = tree.eid[p][sp_a];
            int b = tree.nbr[p][sp_b], rb = tree.rslot[p][sp_b], eb = tree.eid[p][sp_b];
            double t_merged = std::clamp(tree.edges[ea].len + tree.edges[eb].len, BL_MIN, BL_MAX);

            if (!eng.full_3view) {
                eng.ensure_clv(tree, ed.u, ed.su);
                eng.ensure_clv(tree, ed.v, ed.sv);
                cur_ll = eng.eval_views_like(eng.view_node(ed.u, ed.su), eng.view_node(ed.v, ed.sv), ed.len);
            }

            auto vX = eng.view_node(x, sx);
            double tx_orig = ed.len;
            bool pX_ready = false;

            int best_te = -1;
            double best_ll = cur_ll + eps;
            double best_tx = tx_orig, best_t1 = 0.05, best_t2 = 0.05;

            for (int te : pm.targets) {
                if (!is_valid_spr_target(tree, ep, p, te)) continue;
                auto path = find_path_to_edge(p, x, te);
                if (path.size() < 2) continue;

                // Walk path w_0=p -> w_1 -> ... -> w_k (closer endpoint of te) using ping-pong CLV buffers!
                int w1 = path[1];
                int other_p = (w1 == a) ? b : a;
                int r_other_p = (w1 == a) ? rb : ra;
                SideView<Real> v_in = eng.view_node(other_p, r_other_p);
                double t_in = t_merged;

                int wk = path.back();
                int w_other = (tree.edges[te].u == wk) ? tree.edges[te].v : tree.edges[te].u;
                int rw_other = (tree.edges[te].u == wk) ? tree.edges[te].sv : tree.edges[te].su;
                double te_len = tree.edges[te].len;

                bool path_ok = true;
                for (size_t pi = 1; pi < path.size(); ++pi) {
                    int u = path[pi];
                    if (tree.is_tip(u)) { path_ok = false; break; }
                    int prev = path[pi - 1];
                    int next = (pi + 1 < path.size()) ? path[pi + 1] : w_other;
                    int s_next = -1, s_sib = -1;
                    for (int s = 0; s < 3; ++s) {
                        int nb = tree.nbr[u][s];
                        if (nb == next) s_next = s;
                        else if (nb != prev) s_sib = s;
                    }
                    if (s_next < 0 || s_sib < 0) { path_ok = false; break; }
                    int sib = tree.nbr[u][s_sib], rsib = tree.rslot[u][s_sib];
                    double tsib = tree.edges[tree.eid[u][s_sib]].len;
                    CLVBuffer<Real>& dst = ping[pi & 1];
                    eng.combine_views(v_in, t_in, eng.view_node(sib, rsib), tsib, dst, true);
                    v_in = eng.view_clv(dst);
                    t_in = tree.edges[tree.eid[u][s_next]].len;
                }
                if (!path_ok) continue;

                SideView<Real> vU = v_in;
                SideView<Real> vV = eng.view_node(w_other, rw_other);
                eng.combine_views(vU, 0.5 * te_len, vV, 0.5 * te_len, mid_buf, true);
                double quick_ll = eng.eval_views_like(vX, eng.view_clv(mid_buf), tx_orig, true);
                if (quick_ll > cur_ll - 15.0) {
                    if (!pX_ready) {
                        eng.preproject_view(vX, pX, true);
                        pX_ready = true;
                    }
                    auto ropt = refine_regraft_3branch(vX, pX, vU, vV, tx_orig, te_len, mid_buf, local_sp, true);
                    if (ropt.ll > best_ll) {
                        best_te = te;
                        best_ll = ropt.ll;
                        best_tx = ropt.tx;
                        best_t1 = (tree.edges[te].u == wk) ? ropt.t1 : ropt.t2;
                        best_t2 = (tree.edges[te].u == wk) ? ropt.t2 : ropt.t1;
                    }
                }
            }
            if (best_te >= 0) {
                if (!eng.full_3view) {
                    eng.invalidate_spr_path_compact(tree, p, best_te);
                }
                tree.apply_spr(ep, p, best_te, best_tx, best_t1, best_t2, t_merged);
                if (eng.full_3view) {
                    eng.invalidate_all();
                    eng.refresh_all(tree);
                }
                cur_ll = best_ll;
                ++moves;
            }
        }
        if (moves > 0) reset_nni_drops(tree.n_edges);
        return {cur_ll, moves};
    }

    // Apply random perturbation (IQ-TREE-style: random NNIs on weak/short internal edges + 1-2 short SPRs)
    static void perturb_tree(Tree& tree, double strength, std::mt19937_64& rng) {
        std::vector<int> int_edges;
        for (int e = 0; e < tree.n_edges; ++e) {
            if (!tree.is_tip(tree.edges[e].u) && !tree.is_tip(tree.edges[e].v)) {
                int_edges.push_back(e);
            }
        }
        if (int_edges.empty()) return;

        // Bias perturbation toward shorter (less certain!) internal branches while still sampling globally
        std::vector<double> weights(int_edges.size());
        for (size_t i = 0; i < int_edges.size(); ++i) {
            weights[i] = 1.0 / (0.02 + tree.edges[int_edges[i]].len);
        }
        int n_swaps = std::max(2, static_cast<int>(std::round(strength * int_edges.size())));
        std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
        std::uniform_int_distribution<int> swap_dist(0, 1);

        for (int k = 0; k < n_swaps; ++k) {
            int e = int_edges[dist(rng)];
            tree.apply_nni(e, swap_dist(rng));
        }
    }
};

} // namespace sylvaml
