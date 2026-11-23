#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "likelihood.hpp"
#include "model.hpp"
#include "msa.hpp"
#include "search.hpp"
#include "start_tree.hpp"
#include "tree.hpp"

using namespace sylvaml;

static double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

template <typename Real>
Tree run_ml_pipeline(const MSA& msa, int threads, std::chrono::steady_clock::time_point t0) {
    int N = msa.n_taxa;
    SubstModel model;
    model.init(msa);

    // Handle trivial N <= 3
    if (N <= 3) {
        Tree tr;
        tr.allocate(N);
        if (N == 2) {
            tr.deg[0] = tr.deg[1] = 1;
            tr.connect(0, 0, 1, 0, 0, 0.1);
            tr.cur_nodes = 2;
            tr.cur_edges = 1;
            LikelihoodEngine<Real> eng(msa, model, threads);
            SearchEngine<Real> srch(msa, model, eng, threads);
            srch.optimize_branches_euler(tr, 2, 10, 1e-6, 1e-6);
        } else if (N == 3) {
            tr.init_star3(0, 1, 2);
            LikelihoodEngine<Real> eng(msa, model, threads);
            SearchEngine<Real> srch(msa, model, eng, threads);
            srch.optimize_branches_euler(tr, 4, 10, 1e-6, 1e-6);
        }
        return tr;
    }

    LikelihoodEngine<Real> eng(msa, model, threads);
    SearchEngine<Real> srch(msa, model, eng, threads);

    std::cerr << "[SylvaML] N=" << msa.n_orig_taxa << " (unique=" << N << "), L=" << msa.orig_length
              << " (patterns=" << msa.num_patterns << ", gap=" << std::fixed << std::setprecision(1)
              << (100.0 * msa.gap_fraction) << "%), alpha=" << (msa.alphabet == Alphabet::DNA ? "DNA" : "AA")
              << ", CLV=" << (sizeof(Real) == 4 ? "f32" : "f64")
              << ", mode=" << (eng.full_3view ? "3view" : "compact")
              << ", site_omp=" << (eng.use_site_omp ? "on" : "off")
              << ", threads=" << threads << "\n";

    // =========================================================================
    // STAGE 1: Diverse Starting Trees (Parsimony + Parsimony-SPR, and BioNJ)
    // =========================================================================
    std::vector<Tree> candidates;
    std::vector<std::string> cand_names;

    double est_work = static_cast<double>(N) * msa.num_patterns * msa.num_states * (1.0 - 0.5 * msa.gap_fraction);
    int64_t pars_wm = static_cast<int64_t>(msa.n_pars_words) * msa.num_states;
    int n_pars_starts = (est_work > 5e7) ? 2 : ((N <= 300) ? 4 : (N <= 2500 ? 3 : 2));
    int pars_spr_rounds = (pars_wm >= 3000) ? 2 : ((N <= 2500) ? 3 : 2);
    int pars_spr_rad = (pars_wm >= 3000) ? 8 : ((N <= 1500) ? 12 : 8);
    int pars_spr_vis = (pars_wm >= 3000) ? 48 : ((N <= 1500) ? 120 : 60);

    {
        std::vector<Tree> pars_trees(n_pars_starts);
        std::vector<int> pars_moves(n_pars_starts, 0);
        {
            ParsimonyEngine pe(msa);
            for (int s = 0; s < n_pars_starts; ++s) {
                uint64_t seed = 20260101ULL + static_cast<uint64_t>(s) * 999983ULL;
                pars_trees[s] = pe.build_stepwise_tree(seed, threads);
            }
        }
        size_t pe_bytes = static_cast<size_t>(std::max(1, 5 * N)) *
                          static_cast<size_t>(msa.num_states) * msa.n_pars_words * sizeof(uint64_t);
        int spr_thr = (pe_bytes == 0) ? 1 : std::min(threads, std::min(n_pars_starts, std::max(1, static_cast<int>((1ULL << 30) / std::max<size_t>(1, pe_bytes)))));
        #pragma omp parallel for num_threads(spr_thr) schedule(dynamic, 1)
        for (int s = 0; s < n_pars_starts; ++s) {
            ParsimonyEngine pe(msa);
            pars_moves[s] = pe.refine_spr(pars_trees[s], pars_spr_rounds, pars_spr_rad, pars_spr_vis);
        }
        for (int s = 0; s < n_pars_starts; ++s) {
            std::cerr << "[SylvaML] Start Pars-" << s << " built (pars_spr=" << pars_moves[s]
                      << ") at " << std::setprecision(2) << elapsed_sec(t0) << "s\n";
            candidates.push_back(std::move(pars_trees[s]));
            cand_names.push_back("Pars-" + std::to_string(s));
        }
    }

    int bionj_idx = -1;
    // Add Gamma-corrected BioNJ candidate (exact for N <= 2000, Backbone-BioNJ + Fitch insertion for N > 2000!)
    if (N <= 2000) {
        auto [ok, bnj] = build_bionj_tree(msa, threads);
        if (ok) {
            std::cerr << "[SylvaML] Start BioNJ built at " << std::setprecision(2) << elapsed_sec(t0) << "s\n";
            bionj_idx = static_cast<int>(candidates.size());
            candidates.push_back(std::move(bnj));
            cand_names.push_back("BioNJ");
        }
    } else {
        auto [ok, bnj] = build_backbone_bionj_tree(msa, 1000, threads);
        if (ok) {
            std::cerr << "[SylvaML] Start Backbone-BioNJ built at " << std::setprecision(2) << elapsed_sec(t0) << "s\n";
            bionj_idx = static_cast<int>(candidates.size());
            candidates.push_back(std::move(bnj));
            cand_names.push_back("Backbone-BioNJ");
        }
    }

    // Score starting candidates under ML (2 rounds of fast branch-length optimization for fair ranking!)
    int best_idx = 0;
    double best_ll = -1e300;
    std::vector<double> cand_lls(candidates.size(), -1e300);
    int init_bl_rounds = 2;

    for (size_t i = 0; i < candidates.size(); ++i) {
        eng.invalidate_all();
        double ll = srch.optimize_branches_fast(candidates[i], init_bl_rounds, 5, 5e-4, 2e-1);
        cand_lls[i] = ll;
        std::cerr << "[SylvaML] Candidate " << cand_names[i] << " init LL=" << std::setprecision(3) << ll
                  << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
        if (ll > best_ll) {
            best_ll = ll;
            best_idx = static_cast<int>(i);
        }
    }

    // Fair post-NNI starting-tree selection between best candidate and top diverse alternative (e.g. BioNJ vs Parsimony)!
    // Fit coarse substitution model FIRST when fast (est_work <= 2e7) so BioNJ vs Parsimony is judged under
    // the estimated GTR+G4 / LG+G4(+F) model rather than flat alpha=1.0!
    Tree tree = std::move(candidates[best_idx]);
    double cur_ll = best_ll;
    bool coarse_model_done = false;
    if (candidates.size() >= 2 && (N <= 300 || (N <= 2000 && est_work <= 2.0e7))) {
        int second_idx = -1;
        if (bionj_idx >= 0 && bionj_idx != best_idx) {
            second_idx = bionj_idx; // Always give BioNJ a fair post-NNI shot against Parsimony!
        } else {
            double second_ll = -1e300;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (static_cast<int>(i) == best_idx) continue;
                if (cand_lls[i] > second_ll) { second_ll = cand_lls[i]; second_idx = static_cast<int>(i); }
            }
        }
        eng.invalidate_all();
        cur_ll = srch.optimize_branches_fast(tree, 2, 5, 3e-4, 1e-1, false);
        cur_ll = srch.optimize_model(tree, cur_ll, false, /*test_aa_freqs=*/(msa.alphabet == Alphabet::AA), false);
        coarse_model_done = true;
        std::cerr << "[SylvaML] Coarse model opt LL=" << std::setprecision(3) << cur_ll
                  << " alpha=" << std::setprecision(4) << model.alpha
                  << (model.use_emp_freqs_aa ? " (+F)" : "")
                  << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";

        srch.reset_nni_drops(tree.n_edges);
        auto [ll1, m1] = srch.run_nni(tree, cur_ll, false, 0.5, 5e-2, 15);
        (void)m1; (void)ll1;
        cur_ll = srch.optimize_branches_fast(tree, 2, 5, 3e-4, 1e-1);
        if (second_idx >= 0) {
            Tree alt = std::move(candidates[second_idx]);
            eng.invalidate_all();
            double alt_ll = srch.optimize_branches_fast(alt, 2, 5, 3e-4, 1e-1);
            srch.reset_nni_drops(alt.n_edges);
            auto [ll2, m2] = srch.run_nni(alt, alt_ll, false, 0.5, 5e-2, 15);
            (void)m2;
            ll2 = srch.optimize_branches_fast(alt, 2, 5, 3e-4, 1e-1);
            if (ll2 > cur_ll + 1e-2) {
                std::cerr << "[SylvaML] Alt starting tree (" << cand_names[second_idx]
                          << ") won after quick NNI: " << std::setprecision(3) << ll2
                          << " vs " << cur_ll << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
                tree = std::move(alt);
                cur_ll = ll2;
            }
        }
    }
    candidates.clear();
    eng.invalidate_all();
    srch.reset_nni_drops(tree.n_edges);

    // =========================================================================
    // STAGE 2: Coarse Model Opt + 2-Stage NNI + Thorough Model Opt + Tight BL
    // =========================================================================
    if (!coarse_model_done) {
        cur_ll = srch.optimize_branches_fast(tree, 3, 6, 2e-4, 5e-2, false);
        cur_ll = srch.optimize_model(tree, cur_ll, false, /*test_aa_freqs=*/(msa.alphabet == Alphabet::AA), false);
        std::cerr << "[SylvaML] Coarse model opt LL=" << std::setprecision(3) << cur_ll
                  << " alpha=" << std::setprecision(4) << model.alpha
                  << (model.use_emp_freqs_aa ? " (+F)" : "")
                  << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
    }

    // Fast 1-branch NNI cleanup first, then selective 5-branch NNI polish!
    auto [ll_nni1a, mv_nni1a] = srch.run_nni(tree, cur_ll, /*do_5branch=*/false, 0.5, 1e-2, 30);
    cur_ll = srch.optimize_branches_fast(tree, 2, 6, 1e-4, 2e-2, false);
    auto [ll_nni1b, mv_nni1b] = srch.run_nni(tree, cur_ll, /*do_5branch=*/true, 1.5, 1e-3, 25);
    cur_ll = srch.optimize_branches_fast(tree, 2, 6, 1e-4, 2e-2, false);
    (void)ll_nni1a; (void)ll_nni1b;
    std::cerr << "[SylvaML] Post-NNI-1 LL=" << std::setprecision(3) << cur_ll
              << " (moves=" << (mv_nni1a + mv_nni1b) << ", " << std::setprecision(2) << elapsed_sec(t0) << "s)\n";

    // Thorough model optimization (GTR rates + ML freqs + alpha; AA alpha + optional +I check)
    cur_ll = srch.optimize_model(tree, cur_ll, /*thorough=*/true, false, /*test_pinv=*/true);
    std::cerr << "[SylvaML] Thorough model opt LL=" << std::setprecision(3) << cur_ll
              << " alpha=" << std::setprecision(4) << model.alpha
              << " pinv=" << model.pinv
              << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";

    // Polish NNI under refined model (also populates fresh exact edge_nni_drop for SPR!)
    auto [ll_nni2, mv_nni2] = srch.run_nni(tree, cur_ll, true, 1.5, 1e-3, 25);
    (void)ll_nni2; (void)mv_nni2;
    cur_ll = srch.optimize_branches_fast(tree, 3, 6, 1e-4, 1e-2, /*use_3color_polish=*/true);

    // =========================================================================
    // STAGE 3: Adaptive Escalating Lazy ML-SPR + Global Parsimony-SPR + NNI
    // =========================================================================
    double spr_budget_s = (N <= 300) ? 120.0 : (N <= 2500 ? 1800.0 : 7200.0);
    int spr_rad1 = (N <= 300) ? 10 : (N <= 2500 ? 6 : 5);
    int spr_vis1 = (N <= 300) ? 200 : (N <= 2500 ? 80 : 48);
    int spr_rounds1 = (N <= 2500) ? 12 : 10;
    double spr_cut1 = (N <= 300) ? 30.0 : (N <= 2500 ? 22.0 : 16.0);
    double stop_gain1 = std::max(0.1, 1e-6 * std::fabs(cur_ll));

    // Pass A: Converge fast local Lazy ML-SPR!
    auto [ll_spr1, mv_spr1] = srch.run_spr(tree, cur_ll, spr_rounds1, spr_rad1, spr_vis1,
                                           spr_cut1, 1e-2, spr_budget_s, t0, stop_gain1);
    cur_ll = ll_spr1;
    std::cerr << "[SylvaML] Post-SPR-1 LL=" << std::setprecision(3) << cur_ll
              << " (moves=" << mv_spr1 << ", " << std::setprecision(2) << elapsed_sec(t0) << "s)\n";

    if (mv_spr1 > 0) {
        auto [ll_n, mn] = srch.run_nni(tree, cur_ll, true, 1.5, 1e-3, 30);
        cur_ll = ll_n;
        cur_ll = srch.optimize_branches_fast(tree, 2, 6, 1e-4, 2e-2);
    }

    // Pass B/C: Adaptive Escalating Global-Parsimony-SPR + Deeper Local ML-SPR Convergence Loop!
    // Exits right after cycle 0 on already-converged trees (zero overhead!), while continuing to climb
    // on hard short/deep and 10,000-taxon alignments until SPR genuinely converges!
    {
        int prev_moves = mv_spr1;
        int cur_rad = spr_rad1;
        int max_cycles = 3;
        int conv_thresh = std::max(4, N / 400);

        for (int cyc = 0; cyc < max_cycles; ++cyc) {
            if (elapsed_sec(t0) >= spr_budget_s * 0.55) break;

            int mv_g = 0;
            if (N >= 20) {
                int max_sub = (N <= 300) ? 40 : (N <= 2500 ? 80 : 150);
                auto [ll_g, mg] = srch.run_global_parsimony_spr(tree, cur_ll, cur_rad, max_sub, 3, 1e-2);
                cur_ll = ll_g;
                mv_g = mg;
                if (mv_g > 0) {
                    std::cerr << "[SylvaML] Global-Pars-SPR-" << (cyc + 1) << " LL=" << std::setprecision(3) << cur_ll
                              << " (moves=" << mv_g << ", " << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
                    auto [ll_n, mn] = srch.run_nni(tree, cur_ll, true, 1.5, 1e-3, 25);
                    (void)mn;
                    cur_ll = ll_n;
                }
            }

            bool do_deep_spr = (cyc == 0) ? (prev_moves >= 2 || mv_g > 0 || N >= 300)
                                          : (prev_moves + mv_g >= conv_thresh);
            if (!do_deep_spr) break;

            if (cyc == 0 || (prev_moves + mv_g >= std::max(15, N / 50))) {
                cur_ll = srch.optimize_model(tree, cur_ll, true, false, false);
            }
            // Re-populate edge_nni_drop before deep SPR!
            auto [ll_nc, mnc] = srch.run_nni(tree, cur_ll, false, 1.0, 2e-3, 15);
            (void)ll_nc; (void)mnc;
            cur_ll = srch.optimize_branches_fast(tree, 3, 6, 1e-4, 1e-2, /*use_3color_polish=*/true);

            int spr_rad_c = (N <= 300) ? (12 + 2 * cyc) : (N <= 2500 ? (9 + 3 * cyc) : (7 + 3 * cyc));
            int spr_vis_c = (N <= 300) ? (260 + 40 * cyc) : (N <= 2500 ? (150 + 40 * cyc) : (80 + 40 * cyc));
            int spr_rounds_c = (N <= 2500) ? 12 : 8;
            double spr_cut_c = spr_cut1 * (1.25 + 0.25 * cyc);

            auto [ll_s2, mv_s2] = srch.run_spr(tree, cur_ll, spr_rounds_c, spr_rad_c, spr_vis_c,
                                               spr_cut_c, 5e-3, spr_budget_s, t0, stop_gain1);
            cur_ll = ll_s2;
            cur_rad = spr_rad_c;
            if (mv_s2 > 0) {
                auto [ll_n2, mn2] = srch.run_nni(tree, cur_ll, true, 2.0, 5e-4, 30);
                (void)mn2;
                cur_ll = ll_n2;
                cur_ll = srch.optimize_branches_fast(tree, 2, 6, 1e-4, 1e-2, false);
                std::cerr << "[SylvaML] Post-SPR-" << (cyc + 2) << " LL=" << std::setprecision(3) << cur_ll
                          << " (moves=" << mv_s2 << ", " << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
            }
            prev_moves = mv_s2;
            if (mv_g + mv_s2 < conv_thresh) break;
        }
    }

    // =========================================================================
    // STAGE 4: IQ-TREE-Style Parallel Stochastic Perturbation Ratchet!
    // Escapes even SPR local optima on hard short/deep alignments!
    // =========================================================================
    size_t worker_clv_bytes = static_cast<size_t>(std::max(1, N - 2)) * msa.num_patterns * NUM_CATS *
                              (msa.num_states * sizeof(Real) + sizeof(int32_t));
    int n_ratchet_workers = std::min(threads, std::max(1, static_cast<int>((4ULL << 30) / std::max<size_t>(1, worker_clv_bytes))));
    bool ratchet_full_spr = (N <= 350 && est_work <= 3.0e6);
    bool do_ratchet = (N <= 1500 && !eng.use_site_omp && est_work <= 1.5e7 &&
                       worker_clv_bytes <= (4ULL << 30) &&
                       elapsed_sec(t0) < 45.0);
    if (do_ratchet) {
        int n_workers = n_ratchet_workers;
        int max_waves = ratchet_full_spr ? ((N <= 150) ? 8 : 6) : 4;
        int patience = ratchet_full_spr ? 3 : 2;
        int stale_waves = 0;

        for (int wave = 0; wave < max_waves && stale_waves < patience; ++wave) {
            if (elapsed_sec(t0) > 45.0) break;

            std::vector<Tree> w_trees(n_workers);
            std::vector<double> w_lls(n_workers, -1e300);

            #pragma omp parallel num_threads(n_workers)
            {
                int tid = omp_get_thread_num();
                std::mt19937_64 rng(7777777ULL + static_cast<uint64_t>(wave) * 1009ULL + static_cast<uint64_t>(tid) * 7919ULL);
                Tree wt = tree;
                double strength = (N <= 350) ? (0.15 + 0.05 * (tid % 6)) : (0.04 + 0.02 * (tid % 5));
                SearchEngine<Real>::perturb_tree(wt, strength, rng);

                SubstModel lmod = model;
                LikelihoodEngine<Real> leng(msa, lmod, 1, /*force_compact=*/true);
                SearchEngine<Real> lsrch(msa, lmod, leng, 1);

                double wll = lsrch.optimize_branches_euler(wt, 1, 5, 5e-4, 5e-2);
                auto [ll_a, ma] = lsrch.run_nni(wt, wll, ratchet_full_spr, 1.5, 1e-3, 30);
                wll = ll_a;
                if (ratchet_full_spr) {
                    auto [ll_s, ms] = lsrch.run_spr(wt, wll, 2, 8, 120, 25.0, 5e-3);
                    wll = ll_s;
                    if (ms > 0) {
                        auto [ll_b, mb] = lsrch.run_nni(wt, wll, true, 1.5, 1e-3, 20);
                        wll = ll_b;
                    }
                }
                wll = lsrch.optimize_branches_euler(wt, 2, 6, 1e-4, 1e-2);
                w_trees[tid] = std::move(wt);
                w_lls[tid] = wll;
            }

            int best_w = 0;
            for (int t = 1; t < n_workers; ++t) {
                if (w_lls[t] > w_lls[best_w]) best_w = t;
            }
            if (w_lls[best_w] > cur_ll + 0.05) {
                std::cerr << "[SylvaML] Ratchet wave " << wave << " improved LL: "
                          << std::setprecision(3) << cur_ll << " -> " << w_lls[best_w]
                          << " (" << std::setprecision(2) << elapsed_sec(t0) << "s)\n";
                tree = std::move(w_trees[best_w]);
                cur_ll = w_lls[best_w];
                eng.invalidate_all();
                if (!ratchet_full_spr) {
                    auto [ll_sp, msp] = srch.run_spr(tree, cur_ll, 2, 6, 64, 20.0, 1e-2, 60.0, t0, stop_gain1);
                    cur_ll = ll_sp;
                }
                stale_waves = 0;
            } else {
                ++stale_waves;
            }
        }
    }

    // =========================================================================
    // STAGE 5: Final Model Refinement, Tight NNI Polish & 3-Color Parallel Branch Optimization
    // =========================================================================
    eng.invalidate_all();
    cur_ll = srch.optimize_model(tree, cur_ll, true, false, false);
    auto [ll_fin, mv_fin] = srch.run_nni(tree, cur_ll, true, 2.0, 1e-4, 25);
    cur_ll = ll_fin;
    cur_ll = srch.optimize_branches_fast(tree, 4, 8, 1e-5, 1e-3, /*use_3color_polish=*/true);

    std::cerr << "[SylvaML] Final LL=" << std::setprecision(4) << cur_ll
              << " alpha=" << model.alpha << " pinv=" << model.pinv
              << " elapsed=" << std::setprecision(2) << elapsed_sec(t0) << "s\n";

    tree.verify();
    return tree;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: sylvaml <msa.fasta> <out.nwk> [threads]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string msa_path = argv[1];
    std::string out_path = argv[2];
    int threads = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 1;
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    try {
        MSA msa = MSA::load(msa_path);
        Tree best_tree;

        // Precision selection:
        // - DNA (M=4): double precision (tiny memory, exact Newton-Raphson) unless huge RAM (>24 GB compact)
        // - Protein (M=20): float CLVs (with double spectral Newton-Raphson & double LL!) when N*P >= 80,000
        //   for 2x faster AVX2 SIMD and 2x lower peak RAM on 41k-column supermatrices!
        bool use_float_clv = false;
        if (msa.alphabet == Alphabet::AA) {
            if (static_cast<uint64_t>(msa.n_taxa) * msa.num_patterns >= 80000ULL) {
                use_float_clv = true;
            }
        } else {
            size_t compact_d = static_cast<size_t>(std::max(1, msa.n_taxa - 2)) *
                               static_cast<size_t>(msa.num_patterns) * NUM_CATS * 4 * sizeof(double);
            if (compact_d > (24ULL << 30)) use_float_clv = true;
        }

        if (use_float_clv) {
            best_tree = run_ml_pipeline<float>(msa, threads, t0);
        } else {
            best_tree = run_ml_pipeline<double>(msa, threads, t0);
        }

        std::string nwk = best_tree.to_newick(msa);
        std::ofstream out(out_path);
        if (!out) throw std::runtime_error("Cannot open output file: " + out_path);
        out << nwk << "\n";
        out.close();
        if (!out) throw std::runtime_error("Error writing output file: " + out_path);
    } catch (const std::exception& e) {
        std::cerr << "[SylvaML ERROR] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
